//! Sparse matrix indexed by **named DOFs** `(NodeId, field_name)`.
//!
//! Hierarchy:
//!
//! - [`SubMatrix`] — one COO block.  Structure is fully declared at
//!   construction time via two POI1 [`SubMesh`] handles (row/col node
//!   sets), two variable-name lists (dual / primal), and a
//!   [`DofOrdering`] that maps `(node_local_idx, var_idx)` to a flat
//!   matrix-row or -column index.  The node sets are **read from the
//!   supports**, never copied into the block: the supports are sealed, so
//!   the numbering cannot drift (see `book/src/developper/parallelisme.md`
//!   § Zéro-copie).  The actual non-zeros are stored in a
//!   [`nalgebra_sparse::CooMatrix`]; [`SubMatrix::add_entry`] appends
//!   triplets that accumulate when read or assembled.
//! - [`Matrix`] — aggregate of [`SubMatrix`] blocks (one
//!   `Vec<Handle<SubMatrix>>`), produced by the assemblers of
//!   [`crate::ops::matrix`] (one or several blocks per sub-model), plus its
//!   **assembled values**: one CSR, the matrix the solver reads. The sizes,
//!   DOF lists and supports read the blocks; the values read the CSR.
//!
//! Each [`SubMatrix`] declares what share of the matrix's symmetry it carries
//! ([`Symmetry`]), and the aggregate [`Matrix`] adds those declarations up
//! ([`Matrix::symmetric`]). Storage is never de-duplicated — a symmetric matrix
//! still holds both triangles — but the declaration *is* consulted: it decides
//! whether the assembled CSR may be handed to the factorization as its own CSC.
//!
//! # DOF layout
//!
//! Given a [`SubMatrix`] with `n_rn` row-support nodes, `n_dv` dual
//! variables, and [`DofOrdering::NodesThenVars`]:
//!
//! ```text
//! row index i = node_local * n_dv + var_idx
//! ```
//!
//! With [`DofOrdering::VarsThenNodes`]:
//!
//! ```text
//! row index i = var_idx * n_rn + node_local
//! ```
//!
//! The same formula applies symmetrically to columns with `n_cn` (col
//! nodes) and `n_pv` (primal variables).
//!
//! # Example — single block
//!
//! ```
//! use pyrucast::coords::Coords;
//! use pyrucast::atoms::ElementType;
//! use pyrucast::containers::mesh::SubMesh;
//! use pyrucast::atoms::Node;
//! use pyrucast::containers::matrix::{DofOrdering, SubMatrix, Symmetry};
//! use pyrucast::handle::Handle;
//!
//! let coords = Handle::new(Coords::new(1).unwrap());
//! let a = Node::create_in(coords.clone(), &[0.0]).unwrap();
//! let b = Node::create_in(coords.clone(), &[1.0]).unwrap();
//! let mut sm = SubMesh::new(coords.clone(), ElementType::POI1);
//! sm.add_cell(&[a.id()]).unwrap();
//! sm.add_cell(&[b.id()]).unwrap();
//! let support = Handle::new(sm);
//!
//! let mut k = SubMatrix::new(
//!     support.clone(), support.clone(),
//!     vec!["q".into()], vec!["T".into()],
//!     DofOrdering::NodesThenVars, Symmetry::Full,
//! )?;
//! k.add_entry(a.id(), "q", a.id(), "T",  2.0).unwrap();
//! k.add_entry(a.id(), "q", b.id(), "T", -1.0).unwrap();
//! k.add_entry(b.id(), "q", a.id(), "T", -1.0).unwrap();
//! k.add_entry(b.id(), "q", b.id(), "T",  2.0).unwrap();
//!
//! assert_eq!(k.n_rows(), 2);
//! assert_eq!(k.n_cols(), 2);
//! assert!(k.is_symmetric());
//! assert_eq!(k.get(a.id(), "q", a.id(), "T").unwrap(), 2.0);
//! # Ok::<(), pyrucast::PyrucastError>(())
//! ```

use crate::aggregate::Aggregate;
use crate::atoms::NodeId;
use crate::containers::element_field::SubElementField;
use crate::containers::field::max_or_nan;
use crate::containers::finite_element_space::SubFiniteElementSpace;
use crate::containers::mesh::Mesh;
use crate::containers::mesh::SubMesh;
use crate::containers::model::SubModel;
use crate::containers::node_field::{NodeField, SubNodeField};
use crate::coords::Coords;
use crate::error::{PyrucastError, Result};
use crate::handle::{Handle, ReadGuard};
use crate::models::{MatrixKind, Physics, RelationSense, IMPOSED};
use crate::parallel::*;
use nalgebra::DMatrix;
use nalgebra_sparse::{CooMatrix, CscMatrix, CsrMatrix};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::fmt;
use std::sync::atomic::AtomicU64;

/// A single COO entry with DOFs materialised as `(NodeId, var_name)` pairs:
/// `(row_node, row_var, col_node, col_var, value)`.
///
/// ```
/// # use pyrucast::aggregate::Aggregate;
/// # use pyrucast::atoms::{ElementType, Node};
/// # use pyrucast::containers::matrix::{DofOrdering, Matrix, SubMatrix, Symmetry};
/// # use pyrucast::containers::mesh::SubMesh;
/// # use pyrucast::coords::Coords;
/// # use pyrucast::handle::Handle;
/// # let coords = Handle::new(Coords::new(1).unwrap());
/// # let a = Node::create_in(coords.clone(), &[0.0]).unwrap();
/// # let b = Node::create_in(coords.clone(), &[1.0]).unwrap();
/// # let support = {
/// #     let mut sm = SubMesh::new(coords.clone(), ElementType::POI1);
/// #     sm.add_cell(&[a.id()]).unwrap();
/// #     sm.add_cell(&[b.id()]).unwrap();
/// #     Handle::new(sm)
/// # };
/// # let bloc = || {
/// #     let mut z = SubMatrix::new(
/// #         support.clone(), support.clone(), vec!["q".into()], vec!["T".into()],
/// #         DofOrdering::NodesThenVars, Symmetry::Full).unwrap();
/// #     z.add_entry(a.id(), "q", a.id(), "T", 2.0).unwrap();
/// #     z.add_entry(a.id(), "q", b.id(), "T", -1.0).unwrap();
/// #     z.add_entry(b.id(), "q", a.id(), "T", -1.0).unwrap();
/// #     z.add_entry(b.id(), "q", b.id(), "T", 2.0).unwrap();
/// #     z
/// # };
/// # use pyrucast::containers::matrix::MatrixEntry;
/// // An entry whose DOFs are **materialized**: no more indices, but
/// // `(node, variable)` already resolved.
/// let entrees: Vec<MatrixEntry> = bloc().iter_entries()?;
/// assert_eq!(entrees.len(), 4);
/// assert_eq!((entrees[0].1.as_str(), entrees[0].3.as_str()), ("q", "T"));
/// # Ok::<(), pyrucast::PyrucastError>(())
/// ```
pub type MatrixEntry = (NodeId, String, NodeId, String, f64);

// ─── DofOrdering ───────────────────────────────────────────────────────────

/// How `(node_local_idx, var_idx)` maps to a flat matrix-row or -column
/// index inside a [`SubMatrix`].
///
/// ```
/// # use pyrucast::aggregate::Aggregate;
/// # use pyrucast::atoms::{ElementType, Node};
/// # use pyrucast::containers::matrix::{DofOrdering, Matrix, SubMatrix, Symmetry};
/// # use pyrucast::containers::mesh::SubMesh;
/// # use pyrucast::coords::Coords;
/// # use pyrucast::handle::Handle;
/// # let coords = Handle::new(Coords::new(1).unwrap());
/// # let a = Node::create_in(coords.clone(), &[0.0]).unwrap();
/// # let b = Node::create_in(coords.clone(), &[1.0]).unwrap();
/// # let support = {
/// #     let mut sm = SubMesh::new(coords.clone(), ElementType::POI1);
/// #     sm.add_cell(&[a.id()]).unwrap();
/// #     sm.add_cell(&[b.id()]).unwrap();
/// #     Handle::new(sm)
/// # };
/// # let bloc = || {
/// #     let mut z = SubMatrix::new(
/// #         support.clone(), support.clone(), vec!["q".into()], vec!["T".into()],
/// #         DofOrdering::NodesThenVars, Symmetry::Full).unwrap();
/// #     z.add_entry(a.id(), "q", a.id(), "T", 2.0).unwrap();
/// #     z.add_entry(a.id(), "q", b.id(), "T", -1.0).unwrap();
/// #     z.add_entry(b.id(), "q", a.id(), "T", -1.0).unwrap();
/// #     z.add_entry(b.id(), "q", b.id(), "T", 2.0).unwrap();
/// #     z
/// # };
/// // Two ways to flatten `(node, variable)` into a row index. On two nodes
/// // and two variables, they coincide only at the ends.
/// assert_eq!(DofOrdering::NodesThenVars.to_index(1, 0, 2, 2), 2);
/// assert_eq!(DofOrdering::VarsThenNodes.to_index(1, 0, 2, 2), 1);
/// # Ok::<(), pyrucast::PyrucastError>(())
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum DofOrdering {
    /// `index = var_idx * n_nodes + node_local`
    ///
    /// All nodes for variable 0, then all nodes for variable 1, …
    VarsThenNodes,
    /// `index = node_local * n_vars + var_idx`
    ///
    /// All variables for node 0, then all variables for node 1, …
    NodesThenVars,
}

impl crate::named::Named for DofOrdering {
    const LABEL: &'static str = "ordering";
    const VALUES: &'static [Self] = &[DofOrdering::NodesThenVars, DofOrdering::VarsThenNodes];

    fn name(self) -> &'static str {
        match self {
            DofOrdering::NodesThenVars => "nodes_then_vars",
            DofOrdering::VarsThenNodes => "vars_then_nodes",
        }
    }
}

impl DofOrdering {
    /// `(node_local, var_idx)` → flat matrix index.
    ///
    /// ```
    /// # use pyrucast::aggregate::Aggregate;
    /// # use pyrucast::atoms::{ElementType, Node};
    /// # use pyrucast::containers::matrix::{DofOrdering, Matrix, SubMatrix, Symmetry};
    /// # use pyrucast::containers::mesh::SubMesh;
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # let coords = Handle::new(Coords::new(1).unwrap());
    /// # let a = Node::create_in(coords.clone(), &[0.0]).unwrap();
    /// # let b = Node::create_in(coords.clone(), &[1.0]).unwrap();
    /// # let support = {
    /// #     let mut sm = SubMesh::new(coords.clone(), ElementType::POI1);
    /// #     sm.add_cell(&[a.id()]).unwrap();
    /// #     sm.add_cell(&[b.id()]).unwrap();
    /// #     Handle::new(sm)
    /// # };
    /// # let bloc = || {
    /// #     let mut z = SubMatrix::new(
    /// #         support.clone(), support.clone(), vec!["q".into()], vec!["T".into()],
    /// #         DofOrdering::NodesThenVars, Symmetry::Full).unwrap();
    /// #     z.add_entry(a.id(), "q", a.id(), "T", 2.0).unwrap();
    /// #     z.add_entry(a.id(), "q", b.id(), "T", -1.0).unwrap();
    /// #     z.add_entry(b.id(), "q", a.id(), "T", -1.0).unwrap();
    /// #     z.add_entry(b.id(), "q", b.id(), "T", 2.0).unwrap();
    /// #     z
    /// # };
    /// // `NodesThenVars`: every variable of node 0, then those of node 1.
    /// assert_eq!(DofOrdering::NodesThenVars.to_index(1, 1, 2, 2), 3);
    /// // `VarsThenNodes`: every node of variable 0, then those of variable 1.
    /// assert_eq!(DofOrdering::VarsThenNodes.to_index(1, 1, 2, 2), 3);
    /// # Ok::<(), pyrucast::PyrucastError>(())
    /// ```
    pub fn to_index(
        self,
        node_local: usize,
        var_idx: usize,
        n_nodes: usize,
        n_vars: usize,
    ) -> usize {
        match self {
            DofOrdering::VarsThenNodes => var_idx * n_nodes + node_local,
            DofOrdering::NodesThenVars => node_local * n_vars + var_idx,
        }
    }

    /// flat matrix index → `(node_local, var_idx)`.
    ///
    /// ```
    /// # use pyrucast::aggregate::Aggregate;
    /// # use pyrucast::atoms::{ElementType, Node};
    /// # use pyrucast::containers::matrix::{DofOrdering, Matrix, SubMatrix, Symmetry};
    /// # use pyrucast::containers::mesh::SubMesh;
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # let coords = Handle::new(Coords::new(1).unwrap());
    /// # let a = Node::create_in(coords.clone(), &[0.0]).unwrap();
    /// # let b = Node::create_in(coords.clone(), &[1.0]).unwrap();
    /// # let support = {
    /// #     let mut sm = SubMesh::new(coords.clone(), ElementType::POI1);
    /// #     sm.add_cell(&[a.id()]).unwrap();
    /// #     sm.add_cell(&[b.id()]).unwrap();
    /// #     Handle::new(sm)
    /// # };
    /// # let bloc = || {
    /// #     let mut z = SubMatrix::new(
    /// #         support.clone(), support.clone(), vec!["q".into()], vec!["T".into()],
    /// #         DofOrdering::NodesThenVars, Symmetry::Full).unwrap();
    /// #     z.add_entry(a.id(), "q", a.id(), "T", 2.0).unwrap();
    /// #     z.add_entry(a.id(), "q", b.id(), "T", -1.0).unwrap();
    /// #     z.add_entry(b.id(), "q", a.id(), "T", -1.0).unwrap();
    /// #     z.add_entry(b.id(), "q", b.id(), "T", 2.0).unwrap();
    /// #     z
    /// # };
    /// // The exact inverse of `to_index`, for both layouts.
    /// for o in [DofOrdering::NodesThenVars, DofOrdering::VarsThenNodes] {
    ///     for i in 0..4 {
    ///         let (nl, vi) = o.from_index(i, 2, 2);
    ///         assert_eq!(o.to_index(nl, vi, 2, 2), i);
    ///     }
    /// }
    /// # Ok::<(), pyrucast::PyrucastError>(())
    /// ```
    // Not a constructor: the inverse of `to_index`, named as its pair.
    #[allow(clippy::wrong_self_convention)]
    pub fn from_index(self, idx: usize, n_nodes: usize, n_vars: usize) -> (usize, usize) {
        match self {
            DofOrdering::VarsThenNodes => (idx % n_nodes, idx / n_nodes),
            DofOrdering::NodesThenVars => (idx / n_vars, idx % n_vars),
        }
    }
}

impl crate::dump::Dump for DofOrdering {
    fn render(&self, _opts: &crate::dump::DumpOptions) -> String {
        format!("{self:?}")
    }
}

// ─── SubMatrix ─────────────────────────────────────────────────────────────

/// What a computed block's kernel reads **besides** its material, named per
/// [`MatrixKind`] rather than encoded in an `Option`.
///
/// A stiffness and a mass need nothing; a geometric stiffness needs the current
/// stress; a consistent tangent needs what the constitutive law needs — because
/// it is evaluated at the Gauss point rather than read back from a field that
/// nobody else would consume.
///
/// ```
/// # use pyrucast::containers::matrix::KernelInputs;
/// // A stiffness reads only its material — and that is the default, because
/// // this is the case for three matrix kinds out of four.
/// assert!(matches!(KernelInputs::default(), KernelInputs::MaterialOnly));
/// ```
#[derive(Clone, Default, Serialize, Deserialize)]
pub enum KernelInputs {
    /// Stiffness, mass: the material is enough.
    #[default]
    MaterialOnly,
    /// Geometric stiffness: the current stress.
    State(Handle<SubElementField>),
    /// Consistent tangent: exactly what `behavior::integrate` is given. `start`
    /// is **not** an `Option` — the rest state is materialised at the operator
    /// boundary, so below that line there is always a real field.
    Behavior {
        start: Handle<SubElementField>,
        end: Handle<SubElementField>,
        dt: f64,
    },
}

/// One sparse COO block whose DOF layout is fully described by two POI1
/// sub-meshes and variable-name lists.
///
/// The **row DOF** at matrix index `i` is
/// `(row_support.connectivity()[node_local], dual_vars[var_idx])` where
/// `(node_local, var_idx) = ordering.from_index(i, n_row_nodes, n_dual_vars)`.
/// Columns are symmetric with `col_support` and `primal_vars`. The block keeps
/// **no node list of its own**: it reads its supports in place, which is sound
/// because both are sealed at construction. Their nodes must be **distinct** —
/// the shape `to_poi1` produces — since `node_local` is looked up through
/// [`SubMesh::node_index`], a rank that only matches the position without
/// repeats.
/// The recipe a **computed** [`SubMatrix`] carries *instead of* stored values:
/// how to evaluate its contribution on the fly. The global assembler drives the
/// sub-model's cell kernel of [`kind`](Self::kind) over `fespace`'s cells and
/// scatters the result straight into the global
/// matrix — a computed block never materialises a COO (its own `coo` stays an
/// empty, correctly-sized placeholder, so structural queries still work).
///
/// ```
/// # use pyrucast::models::symmetry::MaterialSymmetry;
/// # use pyrucast::aggregate::Aggregate;
/// # use pyrucast::atoms::{ElementType, Node};
/// # use pyrucast::containers::element_field::ElementField;
/// # use pyrucast::containers::finite_element_space::FiniteElementSpace;
/// # use pyrucast::containers::matrix::{ComputedRecipe, DofOrdering, KernelInputs, SubMatrix, Symmetry};
/// # use pyrucast::models::MatrixKind;
/// # use pyrucast::containers::mesh::{Mesh, SubMesh};
/// # use pyrucast::containers::model::Model;
/// # use pyrucast::coords::Coords;
/// # use pyrucast::handle::Handle;
/// # use pyrucast::ops::element_field;
/// # use pyrucast::ops::model;
/// # let coords = Handle::new(Coords::new(2).unwrap());
/// # let n: Vec<Node> = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]
/// #     .iter().map(|p| Node::create_in(coords.clone(), p).unwrap()).collect();
/// # let mut sm = SubMesh::new(coords.clone(), ElementType::TRI3);
/// # sm.add_cell(&[n[0].id(), n[1].id(), n[2].id()]).unwrap();
/// # let fes = FiniteElementSpace::lagrange1(&Mesh::from_submesh(sm)).unwrap();
/// # let zone = fes.get(0).unwrap();
/// # let support = pyrucast::containers::mesh::SubMesh::to_poi1(&zone.read().submesh());
/// # let model = model::heat_conduction(&fes, MaterialSymmetry::Isotropic).unwrap();
/// # let mat = element_field::material_field(&model, &[("k", 1.0)]).unwrap();
/// // A **computed** block materializes no value: it carries the recipe
/// // that the global assembler unwinds cell by cell, straight into the CSR.
/// let recipe = ComputedRecipe {
///     submodel: model.get(0)?,
///     fespaces: vec![zone.clone()],
///     material: Some(mat.get(0)?),
///     kind: MatrixKind::Stiffness,
///     inputs: KernelInputs::MaterialOnly,
///     col_fespaces: Vec::new(),
/// };
/// let z = SubMatrix::computed(
///     support.clone(), support.clone(), vec!["q".into()], vec!["T".into()],
///     DofOrdering::NodesThenVars, Symmetry::Full, recipe)?;
/// assert!(z.is_computed());
/// // Its structure is complete — hence the structural queries that
/// // work — but it counts **no** stored entry.
/// assert_eq!((z.n_rows(), z.n_cols()), (3, 3));
/// assert_eq!(z.entry_count(), 0);
/// // And nothing can be added to it by hand.
/// # let mut z = z;
/// assert!(z.add_entry(n[0].id(), "q", n[0].id(), "T", 1.0).is_err());
/// # Ok::<(), pyrucast::PyrucastError>(())
/// ```
#[derive(Clone, Serialize, Deserialize)]
pub struct ComputedRecipe {
    /// Sub-model whose element kernel produces the contribution.
    pub submodel: Handle<SubModel>,
    /// FE subspaces the kernel integrates over. Usually one; several (sharing one
    /// submesh, differing by quadrature) for a multi-quadrature element. The
    /// primary (index 0) drives the cell loop and the scatter numbering.
    pub fespaces: Vec<Handle<SubFiniteElementSpace>>,
    /// Material field for the kernel; `Some` iff the physics declares one.
    pub material: Option<Handle<SubElementField>>,
    /// Which element matrix this recipe produces: the scatter picks the
    /// sub-model's kernel of this kind once for the block
    /// ([`SubModelKind::element_stiffness`](crate::models::SubModelKind::element_stiffness)
    /// and the others).
    pub kind: MatrixKind,
    /// What this kind's kernel reads **besides** the material — see
    /// [`KernelInputs`].
    pub inputs: KernelInputs,
    /// FE subspaces carrying the **columns** when this block couples two meshes
    /// (an interface exchange law). **Empty** — the overwhelming case — means
    /// rows and columns live on the same mesh and `fespaces` drives both; the
    /// scatter routes on exactly that emptiness.
    pub col_fespaces: Vec<Handle<SubFiniteElementSpace>>,
}

/// Identity of a symmetric **pair** of blocks — see [`Symmetry::Half`].
///
/// Its high 63 bits are a hash of what defines the pair; bit 0 tells the two
/// members apart. Only the producer that builds both halves mints one, so a
/// `Half` never arrives alone by accident.
///
/// ```
/// # use pyrucast::containers::matrix::{PairId, Symmetry};
/// // Two halves of one pair name the same identity and differ in its low bit.
/// let Symmetry::Half(id) = Symmetry::Half(42 as PairId) else { unreachable!() };
/// assert_eq!(id & !1, 42);
/// ```
pub type PairId = u64;

/// FNV-1a over `bytes`, folded into the running hash `h`.
///
/// Hand-rolled because the pair identity must be **deterministic across runs** —
/// it is serialized, and two saves of the same objects must give the same bytes
/// (`tests/archive.rs`). `DefaultHasher` guarantees no such stability, and a
/// random id would need a dependency this crate does not have.
fn fnv(h: u64, bytes: &[u8]) -> u64 {
    let mut h = h;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

/// The seed every pair hash starts from (the FNV-1a offset basis).
pub(crate) const FNV_SEED: u64 = 0xcbf2_9ce4_8422_2325;

/// Fold a node list into a running pair hash.
pub(crate) fn hash_nodes(h: u64, nodes: &[NodeId]) -> u64 {
    nodes.iter().fold(h, |h, n| fnv(h, &n.0.to_le_bytes()))
}

/// Fold a name into a running pair hash.
pub(crate) fn hash_name(h: u64, name: &str) -> u64 {
    fnv(h, name.as_bytes())
}

/// The two identities of one symmetric pair, from a hash of its content.
///
/// Handed back **together** because they only mean anything together: no
/// producer can obtain one half without the other, which is what keeps a lone
/// `Half` from ever being minted by hand.
///
/// `content` should fold in everything that distinguishes this pair from any
/// other — both supports' nodes and the variable names — through
/// [`hash_nodes`] and [`hash_name`] starting from [`FNV_SEED`].
/// Two genuinely distinct pairs that hashed alike would be *rejected* by
/// [`Matrix::symmetric`], never wrongly accepted: the error is to forget a
/// symmetry, never to invent one.
pub(crate) fn mint_pair(content: u64) -> (PairId, PairId) {
    // Bit 0 is not a property of either block — it is a label saying "these two
    // are not the same one". Which member gets which is irrelevant; that they
    // differ is what the count below relies on.
    let base = content & !1;
    (base, base | 1)
}

/// What share of the matrix's symmetry a [`SubMatrix`] carries.
///
/// The property at stake is the assembled array's: `A[i][j] == A[j][i]` on the
/// CSR. A block **declares** its share and is believed — a model knows what it
/// writes, and nothing here verifies it.
///
/// Declaring correctly is therefore the producer's whole job, and the aggregate
/// adds up declarations without correcting them. In particular an **empty block
/// is symmetric** (it contributes nothing that could break `A = Aᵀ`), so it
/// declares [`Full`](Self::Full) — the rule has no exception for it.
///
/// ```
/// # use pyrucast::containers::matrix::Symmetry;
/// # use pyrucast::named::Named;
/// // Only the two nameable shares can be parsed: a half means nothing alone.
/// assert_eq!(Symmetry::parse("full")?, Symmetry::Full);
/// assert!(Symmetry::parse("half").is_err());
/// # Ok::<(), pyrucast::PyrucastError>(())
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Symmetry {
    /// This block is symmetric on its own — the usual case for a block whose
    /// row and column supports coincide (a stiffness, a mass, a Gram matrix).
    Full,
    /// This block carries **half** of a symmetry: its transpose is the other
    /// block sharing this [`PairId`]. Neither is symmetric alone — a Dirichlet's
    /// `C` and `Cᵀ` are rectangular — and only the aggregate can see whether
    /// both are present.
    Half(PairId),
    /// This block carries none of it.
    None,
}

impl crate::named::Named for Symmetry {
    const LABEL: &'static str = "symmetry";
    // `Half` is deliberately absent: a half cannot be named into existence, it
    // only means anything paired. Refusing "half" with `expected full|none` is
    // the right message for someone declaring a block by hand.
    const VALUES: &'static [Self] = &[Symmetry::Full, Symmetry::None];

    fn name(self) -> &'static str {
        match self {
            Symmetry::Full => "full",
            Symmetry::Half(_) => "half",
            Symmetry::None => "none",
        }
    }
}

///
/// ```
/// # use pyrucast::aggregate::Aggregate;
/// # use pyrucast::atoms::{ElementType, Node};
/// # use pyrucast::containers::matrix::{DofOrdering, Matrix, SubMatrix, Symmetry};
/// # use pyrucast::containers::mesh::SubMesh;
/// # use pyrucast::coords::Coords;
/// # use pyrucast::handle::Handle;
/// # let coords = Handle::new(Coords::new(1).unwrap());
/// # let a = Node::create_in(coords.clone(), &[0.0]).unwrap();
/// # let b = Node::create_in(coords.clone(), &[1.0]).unwrap();
/// # let support = {
/// #     let mut sm = SubMesh::new(coords.clone(), ElementType::POI1);
/// #     sm.add_cell(&[a.id()]).unwrap();
/// #     sm.add_cell(&[b.id()]).unwrap();
/// #     Handle::new(sm)
/// # };
/// # let mut bloc = SubMatrix::new(
/// #     support.clone(), support.clone(), vec!["q".into()], vec!["T".into()],
/// #     DofOrdering::NodesThenVars, Symmetry::Full).unwrap();
/// # bloc.add_entry(a.id(), "q", a.id(), "T", 2.0).unwrap();
/// # bloc.add_entry(b.id(), "q", b.id(), "T", 2.0).unwrap();
/// // A **block**: its row and column supports, its variables
/// // dual and primal, and its entries. Nothing lives in the aggregate.
/// assert_eq!((bloc.n_rows(), bloc.n_cols()), (2, 2));
/// assert_eq!(bloc.dual_vars(), &["q".to_string()]);
/// assert_eq!(bloc.get(a.id(), "q", a.id(), "T").unwrap(), 2.0);
/// # Ok::<(), pyrucast::PyrucastError>(())
/// ```
#[derive(Clone, Serialize, Deserialize)]
pub struct SubMatrix {
    /// POI1 mesh: cell `k` holds the k-th row-support node.
    row_support: Handle<SubMesh>,
    /// POI1 mesh: cell `k` holds the k-th col-support node.
    col_support: Handle<SubMesh>,
    /// Row variable names (dual variables).
    dual_vars: Vec<String>,
    /// Column variable names (primal variables).
    primal_vars: Vec<String>,
    /// `(node_local, var_idx)` ↔ matrix index mapping.
    ordering: DofOrdering,
    /// COO data, sized `(n_row_nodes × n_dual_vars) × (n_col_nodes × n_primal_vars)`.
    #[serde(with = "coo_serde")]
    coo: CooMatrix<f64>,
    /// What share of the matrix's symmetry this block carries — **declared**
    /// by its producer, believed without verification. See [`Symmetry`].
    symmetry: Symmetry,
    /// `Some` ⇒ this is a **computed** block: `coo` is an empty placeholder and
    /// the contribution is produced on the fly by the global assembler from this
    /// recipe. `None` ⇒ **literal** block, `coo` holds the values.
    recipe: Option<ComputedRecipe>,
    /// The set of [`Physics`] natures of the sub-model that produced this block,
    /// set by the assembler ([`crate::ops::matrix`]) for **both** the computed
    /// and the literal path (so a Dirichlet C/Cᵀ pair is tagged too). **Empty**
    /// for a block built directly, outside assembly — nothing tags it — or
    /// carrying several natures for a coupled physics. Consumed by
    /// [`Matrix::filter`](Matrix::filter).
    physics: Vec<Physics>,
    /// Lazy scalar scale applied to every value this block emits — at direct
    /// accessors (`get`, `dense`, …) and at global assembly (`build_global_triplets`,
    /// [`crate::ops::scatter`]) alike. Defaults to `1.0`; set via
    /// `Mul<f64>`/`Div<f64>` ([`std::ops::Mul`], [`std::ops::Div`]) rather than
    /// eagerly rewriting `coo`, so it works for a **computed** block too (its
    /// values don't exist until assembly evaluates the recipe). Never touches
    /// `local_coo_arrays`/`local_triplets`, which stay raw — every consumer of
    /// those applies the factor itself.
    factor: f64,
    /// The sense of the **relation rows** of this block — its rows named
    /// [`IMPOSED`], one per constraint relation.
    /// `Equality` unless the constraint that built it is unilateral; the solver
    /// reads it to know which rows are inequalities, the coefficients being
    /// the row itself. Meaningless on any other row.
    row_sense: RelationSense,
    /// Set once a matrix holding this block is assembled: the assembled values
    /// and the solver's cache were computed from this block's entries, so
    /// [`add_entry`](Self::add_entry) refuses to change them. Not archived: a
    /// reloaded matrix has no values, and its assembly seals the block again.
    #[serde(skip)]
    sealed: bool,
}

/// Seal a block, as [`SubMesh::seal`] seals a zone: the write
/// lock is taken only if the block is not sealed yet, so sealing again a block
/// already sealed coexists with a reader holding it.
fn seal(handle: &Handle<SubMatrix>) {
    if handle.read().sealed {
        return;
    }
    handle.write().sealed = true;
}

impl SubMatrix {
    /// Build a new block.
    ///
    /// `row_support` / `col_support` are POI1 sub-meshes whose cells define
    /// the row/col node sequence, each node **once** — what `to_poi1`
    /// produces, and what every physics hands over. `dual_vars` /
    /// `primal_vars` are the row/column variable names; they must be
    /// non-empty.
    ///
    /// **Errors**: a support that is not a POI1, or that lists a node twice —
    /// the block finds a node's row through [`SubMesh::node_index`], which
    /// ranks the distinct nodes, as a node field does.
    ///
    /// Both supports are sealed here: the block reads their connectivity in
    /// place ever after, it keeps no copy.
    ///
    /// ```
    /// # use pyrucast::aggregate::Aggregate;
    /// # use pyrucast::atoms::{ElementType, Node};
    /// # use pyrucast::containers::matrix::{DofOrdering, SubMatrix, Symmetry};
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # use pyrucast::ops::mesh;
    /// # let coords = Handle::new(Coords::new(1).unwrap());
    /// # let a = Node::create_in(coords.clone(), &[0.0]).unwrap();
    /// # let b = Node::create_in(coords.clone(), &[1.0]).unwrap();
    /// # let support = mesh::poi1_from_nodes(&[a.clone(), b.clone()]).unwrap().get(0).unwrap();
    /// # let mut bloc = SubMatrix::new(
    /// #     support.clone(), support.clone(), vec!["q".into()], vec!["T".into()],
    /// #     DofOrdering::NodesThenVars, Symmetry::Full).unwrap();
    /// # bloc.add_entry(a.id(), "q", a.id(), "T", 2.0).unwrap();
    /// # bloc.add_entry(a.id(), "q", b.id(), "T", -1.0).unwrap();
    /// # bloc.add_entry(b.id(), "q", a.id(), "T", -1.0).unwrap();
    /// # bloc.add_entry(b.id(), "q", b.id(), "T", 2.0).unwrap();
    /// // The block knows its two POI1 supports and its two sets of variables:
    /// // its dimensions follow, nodes × variables on each side.
    /// assert_eq!((bloc.n_rows(), bloc.n_cols()), (2, 2));
    /// ```
    pub fn new(
        row_support: Handle<SubMesh>,
        col_support: Handle<SubMesh>,
        dual_vars: Vec<String>,
        primal_vars: Vec<String>,
        ordering: DofOrdering,
        symmetry: Symmetry,
    ) -> Result<Self> {
        let (nrows, ncols) =
            Self::seal_supports(&row_support, &col_support, &dual_vars, &primal_vars)?;
        Ok(Self {
            row_support,
            col_support,
            dual_vars,
            primal_vars,
            ordering,
            coo: CooMatrix::new(nrows, ncols),
            symmetry,
            recipe: None,
            physics: Vec::new(),
            factor: 1.0,
            row_sense: RelationSense::Equality,
            sealed: false,
        })
    }

    /// Check and seal the two supports, and return the block's dimensions.
    /// The block's row/col numbering *is* these supports' connectivity, read
    /// in place on every access rather than copied; sealing freezes it.
    fn seal_supports(
        row_support: &Handle<SubMesh>,
        col_support: &Handle<SubMesh>,
        dual_vars: &[String],
        primal_vars: &[String],
    ) -> Result<(usize, usize)> {
        row_support
            .read()
            .check_node_support("SubMatrix row support")?;
        col_support
            .read()
            .check_node_support("SubMatrix column support")?;
        SubMesh::seal(row_support);
        SubMesh::seal(col_support);
        let nrows = row_support.read().cell_count() * dual_vars.len();
        let ncols = col_support.read().cell_count() * primal_vars.len();
        Ok((nrows, ncols))
    }

    /// Build a **computed** block: a sized-but-empty placeholder that carries a
    /// [`ComputedRecipe`] instead of values. Its structure (supports, vars,
    /// ordering, dimensions) is fully defined; the values are produced by the
    /// global assembler, which drives `submodel`'s element kernel over
    /// `recipe.fespace` and scatters straight into the global matrix.
    ///
    /// **Errors**: a support as refused by [`new`](Self::new).
    ///
    /// ```
    /// # use pyrucast::models::symmetry::MaterialSymmetry;
    /// # use pyrucast::aggregate::Aggregate;
    /// # use pyrucast::atoms::{ElementType, Node};
    /// # use pyrucast::containers::element_field::ElementField;
    /// # use pyrucast::containers::finite_element_space::FiniteElementSpace;
    /// # use pyrucast::containers::matrix::{ComputedRecipe, DofOrdering, KernelInputs, SubMatrix, Symmetry};
    /// # use pyrucast::models::MatrixKind;
    /// # use pyrucast::containers::mesh::{Mesh, SubMesh};
    /// # use pyrucast::containers::model::Model;
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # use pyrucast::ops::element_field;
    /// # use pyrucast::ops::model;
    /// # let coords = Handle::new(Coords::new(2).unwrap());
    /// # let n: Vec<Node> = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]
    /// #     .iter().map(|p| Node::create_in(coords.clone(), p).unwrap()).collect();
    /// # let mut sm = SubMesh::new(coords.clone(), ElementType::TRI3);
    /// # sm.add_cell(&[n[0].id(), n[1].id(), n[2].id()]).unwrap();
    /// # let fes = FiniteElementSpace::lagrange1(&Mesh::from_submesh(sm)).unwrap();
    /// # let zone = fes.get(0).unwrap();
    /// # let support = pyrucast::containers::mesh::SubMesh::to_poi1(&zone.read().submesh());
    /// # let system = model::heat_conduction(&fes, MaterialSymmetry::Isotropic).unwrap();
    /// # let mat = element_field::material_field(&system, &[("k", 1.0)]).unwrap();
    /// // The same seen from the constructor: a sized, empty template,
    /// // whose values will come from the sub-model's kernel.
    /// let z = SubMatrix::computed(
    ///     support.clone(), support.clone(), vec!["q".into()], vec!["T".into()],
    ///     DofOrdering::NodesThenVars, Symmetry::Full,
    ///     ComputedRecipe {
    ///         submodel: system.get(0)?,
    ///         fespaces: vec![zone.clone()],
    ///         material: Some(mat.get(0)?),
    ///         kind: MatrixKind::Stiffness,
    ///         inputs: KernelInputs::MaterialOnly,
    ///         col_fespaces: Vec::new(),
    ///     })?;
    /// assert!(z.recipe().is_some());
    /// # Ok::<(), pyrucast::PyrucastError>(())
    /// ```
    #[allow(clippy::too_many_arguments)]
    pub fn computed(
        row_support: Handle<SubMesh>,
        col_support: Handle<SubMesh>,
        dual_vars: Vec<String>,
        primal_vars: Vec<String>,
        ordering: DofOrdering,
        symmetry: Symmetry,
        recipe: ComputedRecipe,
    ) -> Result<Self> {
        let (nrows, ncols) =
            Self::seal_supports(&row_support, &col_support, &dual_vars, &primal_vars)?;
        Ok(Self {
            row_support,
            col_support,
            dual_vars,
            primal_vars,
            ordering,
            coo: CooMatrix::new(nrows, ncols),
            symmetry,
            recipe: Some(recipe),
            physics: Vec::new(),
            factor: 1.0,
            row_sense: RelationSense::Equality,
            sealed: false,
        })
    }

    /// Build a block from an already-assembled COO whose indices are this
    /// block's **local** numbering (`(node_local, var_idx)` via `ordering`,
    /// nodes positioned as in `row_support` / `col_support`). Lets an assembler
    /// produce all entries in parallel and hand them over in one shot, bypassing
    /// the per-entry [`add_entry`](Self::add_entry).
    ///
    /// **Errors**: a support as refused by [`new`](Self::new), or a COO whose
    /// size does not match the supports and variables.
    ///
    /// ```
    /// # use pyrucast::aggregate::Aggregate;
    /// # use pyrucast::atoms::{ElementType, Node};
    /// # use pyrucast::containers::matrix::{DofOrdering, Matrix, SubMatrix, Symmetry};
    /// # use pyrucast::containers::mesh::SubMesh;
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # let coords = Handle::new(Coords::new(1).unwrap());
    /// # let a = Node::create_in(coords.clone(), &[0.0]).unwrap();
    /// # let b = Node::create_in(coords.clone(), &[1.0]).unwrap();
    /// # let support = {
    /// #     let mut sm = SubMesh::new(coords.clone(), ElementType::POI1);
    /// #     sm.add_cell(&[a.id()]).unwrap();
    /// #     sm.add_cell(&[b.id()]).unwrap();
    /// #     Handle::new(sm)
    /// # };
    /// # let bloc = || {
    /// #     let mut z = SubMatrix::new(
    /// #         support.clone(), support.clone(), vec!["q".into()], vec!["T".into()],
    /// #         DofOrdering::NodesThenVars, Symmetry::Full).unwrap();
    /// #     z.add_entry(a.id(), "q", a.id(), "T", 2.0).unwrap();
    /// #     z.add_entry(a.id(), "q", b.id(), "T", -1.0).unwrap();
    /// #     z.add_entry(b.id(), "q", a.id(), "T", -1.0).unwrap();
    /// #     z.add_entry(b.id(), "q", b.id(), "T", 2.0).unwrap();
    /// #     z
    /// # };
    /// # use nalgebra_sparse::CooMatrix;
    /// // The assembler's path: produce every entry in parallel,
    /// // then hand them back in one go, without going through `add_entry`.
    /// let mut coo = CooMatrix::new(2, 2);
    /// coo.push(0, 0, 2.0);
    /// coo.push(1, 1, 2.0);
    /// let z = SubMatrix::from_coo(
    ///     support.clone(), support.clone(), vec!["q".into()], vec!["T".into()],
    ///     DofOrdering::NodesThenVars, Symmetry::Full, coo)?;
    /// assert_eq!(z.get(a.id(), "q", a.id(), "T").unwrap(), 2.0);
    /// // Indices are **local** to the block, and its size must match.
    /// assert!(SubMatrix::from_coo(
    ///     support.clone(), support.clone(), vec!["q".into()], vec!["T".into()],
    ///     DofOrdering::NodesThenVars, Symmetry::Full, CooMatrix::new(3, 3)).is_err());
    /// # Ok::<(), pyrucast::PyrucastError>(())
    /// ```
    #[allow(clippy::too_many_arguments)]
    pub fn from_coo(
        row_support: Handle<SubMesh>,
        col_support: Handle<SubMesh>,
        dual_vars: Vec<String>,
        primal_vars: Vec<String>,
        ordering: DofOrdering,
        symmetry: Symmetry,
        coo: CooMatrix<f64>,
    ) -> Result<Self> {
        let (nrows, ncols) =
            Self::seal_supports(&row_support, &col_support, &dual_vars, &primal_vars)?;
        if coo.nrows() != nrows || coo.ncols() != ncols {
            return Err(PyrucastError::Message(format!(
                "from_coo: COO is {}×{} but the support/vars imply {}×{}",
                coo.nrows(),
                coo.ncols(),
                nrows,
                ncols
            )));
        }
        Ok(Self {
            row_support,
            col_support,
            dual_vars,
            primal_vars,
            ordering,
            coo,
            symmetry,
            recipe: None,
            physics: Vec::new(),
            factor: 1.0,
            row_sense: RelationSense::Equality,
            sealed: false,
        })
    }

    /// Whether this is a **computed** block (carries a [`ComputedRecipe`], no
    /// stored values) rather than a literal one.
    ///
    /// ```
    /// # use pyrucast::aggregate::Aggregate;
    /// # use pyrucast::atoms::{ElementType, Node};
    /// # use pyrucast::containers::matrix::{DofOrdering, SubMatrix, Symmetry};
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # use pyrucast::ops::mesh;
    /// # let coords = Handle::new(Coords::new(1).unwrap());
    /// # let a = Node::create_in(coords.clone(), &[0.0]).unwrap();
    /// # let b = Node::create_in(coords.clone(), &[1.0]).unwrap();
    /// # let support = mesh::poi1_from_nodes(&[a.clone(), b.clone()]).unwrap().get(0).unwrap();
    /// # let mut bloc = SubMatrix::new(
    /// #     support.clone(), support.clone(), vec!["q".into()], vec!["T".into()],
    /// #     DofOrdering::NodesThenVars, Symmetry::Full).unwrap();
    /// # bloc.add_entry(a.id(), "q", a.id(), "T", 2.0).unwrap();
    /// # bloc.add_entry(a.id(), "q", b.id(), "T", -1.0).unwrap();
    /// # bloc.add_entry(b.id(), "q", a.id(), "T", -1.0).unwrap();
    /// # bloc.add_entry(b.id(), "q", b.id(), "T", 2.0).unwrap();
    /// // A hand-built block carries its values; a *computed* block carries
    /// // a recipe the assembler unwinds.
    /// assert!(!bloc.is_computed());
    /// ```
    pub fn is_computed(&self) -> bool {
        self.recipe.is_some()
    }

    /// The block's [`ComputedRecipe`], or `None` for a literal block.
    ///
    /// ```
    /// # use pyrucast::aggregate::Aggregate;
    /// # use pyrucast::atoms::{ElementType, Node};
    /// # use pyrucast::containers::matrix::{DofOrdering, SubMatrix, Symmetry};
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # use pyrucast::ops::mesh;
    /// # let coords = Handle::new(Coords::new(1).unwrap());
    /// # let a = Node::create_in(coords.clone(), &[0.0]).unwrap();
    /// # let b = Node::create_in(coords.clone(), &[1.0]).unwrap();
    /// # let support = mesh::poi1_from_nodes(&[a.clone(), b.clone()]).unwrap().get(0).unwrap();
    /// # let mut bloc = SubMatrix::new(
    /// #     support.clone(), support.clone(), vec!["q".into()], vec!["T".into()],
    /// #     DofOrdering::NodesThenVars, Symmetry::Full).unwrap();
    /// # bloc.add_entry(a.id(), "q", a.id(), "T", 2.0).unwrap();
    /// # bloc.add_entry(a.id(), "q", b.id(), "T", -1.0).unwrap();
    /// # bloc.add_entry(b.id(), "q", a.id(), "T", -1.0).unwrap();
    /// # bloc.add_entry(b.id(), "q", b.id(), "T", 2.0).unwrap();
    /// assert!(bloc.recipe().is_none()); // not a recipe: values
    /// ```
    pub fn recipe(&self) -> Option<&ComputedRecipe> {
        self.recipe.as_ref()
    }

    /// The set of [`Physics`] natures of the sub-model that produced this block —
    /// **empty** for a block built outside assembly — nothing tags it — one entry
    /// for a plain physics, several for a coupled one. Set by the assembler on
    /// every block it emits (see [`crate::ops::matrix`]).
    ///
    /// ```
    /// # use pyrucast::aggregate::Aggregate;
    /// # use pyrucast::atoms::{ElementType, Node};
    /// # use pyrucast::containers::matrix::{DofOrdering, SubMatrix, Symmetry};
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # use pyrucast::ops::mesh;
    /// # let coords = Handle::new(Coords::new(1).unwrap());
    /// # let a = Node::create_in(coords.clone(), &[0.0]).unwrap();
    /// # let b = Node::create_in(coords.clone(), &[1.0]).unwrap();
    /// # let support = mesh::poi1_from_nodes(&[a.clone(), b.clone()]).unwrap().get(0).unwrap();
    /// # let mut bloc = SubMatrix::new(
    /// #     support.clone(), support.clone(), vec!["q".into()], vec!["T".into()],
    /// #     DofOrdering::NodesThenVars, Symmetry::Full).unwrap();
    /// # bloc.add_entry(a.id(), "q", a.id(), "T", 2.0).unwrap();
    /// # bloc.add_entry(a.id(), "q", b.id(), "T", -1.0).unwrap();
    /// # bloc.add_entry(b.id(), "q", a.id(), "T", -1.0).unwrap();
    /// # bloc.add_entry(b.id(), "q", b.id(), "T", 2.0).unwrap();
    /// # use pyrucast::models::Physics;
    /// // A hand-built block has no kind: `Matrix::filter` will
    /// // select it by none. Tagging it `Other` makes it reachable.
    /// assert!(bloc.physics().is_empty());
    /// bloc.set_physics(vec![Physics::Other]);
    /// assert_eq!(bloc.physics(), &[Physics::Other]);
    /// ```
    pub fn physics(&self) -> &[Physics] {
        &self.physics
    }

    /// Tag this block with the [`Physics`] nature set of its producing sub-model —
    /// the assembler calls this on each emitted block so [`Matrix::filter`] can
    /// select by nature (matched by containment).
    ///
    /// ```
    /// # use pyrucast::aggregate::Aggregate;
    /// # use pyrucast::atoms::{ElementType, Node};
    /// # use pyrucast::containers::matrix::{DofOrdering, Matrix, SubMatrix, Symmetry};
    /// # use pyrucast::containers::mesh::SubMesh;
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # let coords = Handle::new(Coords::new(1).unwrap());
    /// # let a = Node::create_in(coords.clone(), &[0.0]).unwrap();
    /// # let b = Node::create_in(coords.clone(), &[1.0]).unwrap();
    /// # let support = {
    /// #     let mut sm = SubMesh::new(coords.clone(), ElementType::POI1);
    /// #     sm.add_cell(&[a.id()]).unwrap();
    /// #     sm.add_cell(&[b.id()]).unwrap();
    /// #     Handle::new(sm)
    /// # };
    /// # let bloc = || {
    /// #     let mut z = SubMatrix::new(
    /// #         support.clone(), support.clone(), vec!["q".into()], vec!["T".into()],
    /// #         DofOrdering::NodesThenVars, Symmetry::Full).unwrap();
    /// #     z.add_entry(a.id(), "q", a.id(), "T", 2.0).unwrap();
    /// #     z.add_entry(a.id(), "q", b.id(), "T", -1.0).unwrap();
    /// #     z.add_entry(b.id(), "q", a.id(), "T", -1.0).unwrap();
    /// #     z.add_entry(b.id(), "q", b.id(), "T", 2.0).unwrap();
    /// #     z
    /// # };
    /// # use pyrucast::models::Physics;
    /// // The kind travels with the block up to the assembled matrix:
    /// // this is what `Matrix::filter` reads.
    /// let mut z = bloc();
    /// z.set_physics(vec![Physics::Thermal]);
    /// assert_eq!(z.physics(), &[Physics::Thermal]);
    /// # Ok::<(), pyrucast::PyrucastError>(())
    /// ```
    pub fn set_physics(&mut self, physics: Vec<Physics>) {
        self.physics = physics;
    }

    /// The sense of this block's relation rows (those named
    /// [`IMPOSED`]): `Equality` unless a unilateral
    /// constraint built it. The solver reads it to tell an inequality row from
    /// an equation; the relation's coefficients are the row itself.
    ///
    /// ```
    /// # use pyrucast::models::symmetry::MaterialSymmetry;
    /// # use pyrucast::aggregate::Aggregate;
    /// # use pyrucast::atoms::{ElementType, Node};
    /// # use pyrucast::containers::finite_element_space::FiniteElementSpace;
    /// # use pyrucast::containers::mesh::{Mesh, SubMesh};
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # use pyrucast::models::RelationSense;
    /// # use pyrucast::ops::{element_field, matrix, mesh, model};
    /// # let coords = Handle::new(Coords::new(1).unwrap());
    /// # let n: Vec<Node> = (0..2)
    /// #     .map(|i| Node::create_in(coords.clone(), &[i as f64]).unwrap()).collect();
    /// # let mut sm = SubMesh::new(coords.clone(), ElementType::SEG2);
    /// # sm.add_cell(&[n[0].id(), n[1].id()]).unwrap();
    /// # let fes = FiniteElementSpace::lagrange1(&Mesh::from_submesh(sm)).unwrap();
    /// # let clamp = mesh::poi1_from_nodes(&n[..1]).unwrap();
    /// let bar = model::heat_conduction(&fes, MaterialSymmetry::Isotropic)?;
    /// let floor = model::dirichlet(&clamp, &bar, "T", RelationSense::GreaterEqual)?;
    /// let system = bar.union(&floor)?;
    /// # let materials = element_field::material_field(&system, &[("k", 1.0)])?;
    /// let k = matrix::stiffness(&system, &materials)?;
    /// // The block of the relation row carries the sense of the constraint that
    /// // built it; the conduction's block keeps the default.
    /// let senses: Vec<RelationSense> = k.iter().map(|b| b.read().row_sense()).collect();
    /// assert!(senses.contains(&RelationSense::GreaterEqual));
    /// assert!(senses.contains(&RelationSense::Equality));
    /// # Ok::<(), pyrucast::PyrucastError>(())
    /// ```
    pub fn row_sense(&self) -> RelationSense {
        self.row_sense
    }

    /// Declare the sense of this block's relation rows — what a unilateral
    /// constraint does on its `C` block when it builds it.
    ///
    /// ```
    /// # use pyrucast::aggregate::Aggregate;
    /// # use pyrucast::atoms::{ElementType, Node};
    /// # use pyrucast::containers::matrix::{DofOrdering, SubMatrix, Symmetry};
    /// # use pyrucast::containers::mesh::SubMesh;
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # use pyrucast::models::{RelationSense, IMPOSED};
    /// # let coords = Handle::new(Coords::new(1).unwrap());
    /// # let a = Node::create_in(coords.clone(), &[0.0]).unwrap();
    /// # let support = {
    /// #     let mut sm = SubMesh::new(coords.clone(), ElementType::POI1);
    /// #     sm.add_cell(&[a.id()]).unwrap();
    /// #     Handle::new(sm)
    /// # };
    /// let mut c = SubMatrix::new(
    ///     support.clone(), support.clone(), vec![IMPOSED.into()], vec!["T".into()],
    ///     DofOrdering::NodesThenVars, Symmetry::None)?;
    /// assert_eq!(c.row_sense(), RelationSense::Equality);
    /// c.set_row_sense(RelationSense::LessEqual);
    /// assert_eq!(c.row_sense(), RelationSense::LessEqual);
    /// # Ok::<(), pyrucast::PyrucastError>(())
    /// ```
    pub fn set_row_sense(&mut self, sense: RelationSense) {
        self.row_sense = sense;
    }

    /// The scalar factor applied to every value this block emits (`1.0` unless
    /// scaled via `Mul<f64>`/`Div<f64>`) — see the struct-level field doc for
    /// exactly where it is and isn't applied.
    ///
    /// ```
    /// # use pyrucast::aggregate::Aggregate;
    /// # use pyrucast::atoms::{ElementType, Node};
    /// # use pyrucast::containers::matrix::{DofOrdering, SubMatrix, Symmetry};
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # use pyrucast::ops::mesh;
    /// # let coords = Handle::new(Coords::new(1).unwrap());
    /// # let a = Node::create_in(coords.clone(), &[0.0]).unwrap();
    /// # let b = Node::create_in(coords.clone(), &[1.0]).unwrap();
    /// # let support = mesh::poi1_from_nodes(&[a.clone(), b.clone()]).unwrap().get(0).unwrap();
    /// # let mut bloc = SubMatrix::new(
    /// #     support.clone(), support.clone(), vec!["q".into()], vec!["T".into()],
    /// #     DofOrdering::NodesThenVars, Symmetry::Full).unwrap();
    /// # bloc.add_entry(a.id(), "q", a.id(), "T", 2.0).unwrap();
    /// # bloc.add_entry(a.id(), "q", b.id(), "T", -1.0).unwrap();
    /// # bloc.add_entry(b.id(), "q", a.id(), "T", -1.0).unwrap();
    /// # bloc.add_entry(b.id(), "q", b.id(), "T", 2.0).unwrap();
    /// // The block's scale factor, applied at assembly — what
    /// // `&matrix / dt` sets without rewriting a single value.
    /// assert_eq!(bloc.factor(), 1.0);
    /// ```
    pub fn factor(&self) -> f64 {
        self.factor
    }

    /// Whether the assembler declared this block numerically symmetric.
    ///
    /// ```
    /// # use pyrucast::aggregate::Aggregate;
    /// # use pyrucast::atoms::{ElementType, Node};
    /// # use pyrucast::containers::matrix::{DofOrdering, SubMatrix, Symmetry};
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # use pyrucast::ops::mesh;
    /// # let coords = Handle::new(Coords::new(1).unwrap());
    /// # let a = Node::create_in(coords.clone(), &[0.0]).unwrap();
    /// # let b = Node::create_in(coords.clone(), &[1.0]).unwrap();
    /// # let support = mesh::poi1_from_nodes(&[a.clone(), b.clone()]).unwrap().get(0).unwrap();
    /// # let mut bloc = SubMatrix::new(
    /// #     support.clone(), support.clone(), vec!["q".into()], vec!["T".into()],
    /// #     DofOrdering::NodesThenVars, Symmetry::Full).unwrap();
    /// # bloc.add_entry(a.id(), "q", a.id(), "T", 2.0).unwrap();
    /// # bloc.add_entry(a.id(), "q", b.id(), "T", -1.0).unwrap();
    /// # bloc.add_entry(b.id(), "q", a.id(), "T", -1.0).unwrap();
    /// # bloc.add_entry(b.id(), "q", b.id(), "T", 2.0).unwrap();
    /// assert!(bloc.is_symmetric()); // declared at construction
    /// ```
    pub fn is_symmetric(&self) -> bool {
        matches!(self.symmetry, Symmetry::Full)
    }

    /// What share of the matrix's symmetry this block declares.
    ///
    /// [`is_symmetric`](Self::is_symmetric) answers the yes/no question about
    /// this block alone; this one also tells a half from nothing, which only
    /// [`Matrix::symmetric`] can resolve.
    ///
    /// ```
    /// # use pyrucast::aggregate::Aggregate;
    /// # use pyrucast::atoms::{ElementType, Node};
    /// # use pyrucast::containers::matrix::{DofOrdering, SubMatrix, Symmetry};
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # use pyrucast::ops::mesh;
    /// # let coords = Handle::new(Coords::new(1).unwrap());
    /// # let a = Node::create_in(coords.clone(), &[0.0]).unwrap();
    /// # let support = mesh::poi1_from_nodes(&[a.clone()]).unwrap().get(0).unwrap();
    /// # let bloc = SubMatrix::new(
    /// #     support.clone(), support.clone(), vec!["q".into()], vec!["T".into()],
    /// #     DofOrdering::NodesThenVars, Symmetry::Full).unwrap();
    /// assert_eq!(bloc.symmetry(), Symmetry::Full);
    /// ```
    pub fn symmetry(&self) -> Symmetry {
        self.symmetry
    }

    /// Number of row DOFs = `n_row_nodes × n_dual_vars`.
    ///
    /// ```
    /// # use pyrucast::aggregate::Aggregate;
    /// # use pyrucast::atoms::{ElementType, Node};
    /// # use pyrucast::containers::matrix::{DofOrdering, SubMatrix, Symmetry};
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # use pyrucast::ops::mesh;
    /// # let coords = Handle::new(Coords::new(1).unwrap());
    /// # let a = Node::create_in(coords.clone(), &[0.0]).unwrap();
    /// # let b = Node::create_in(coords.clone(), &[1.0]).unwrap();
    /// # let support = mesh::poi1_from_nodes(&[a.clone(), b.clone()]).unwrap().get(0).unwrap();
    /// # let mut bloc = SubMatrix::new(
    /// #     support.clone(), support.clone(), vec!["q".into()], vec!["T".into()],
    /// #     DofOrdering::NodesThenVars, Symmetry::Full).unwrap();
    /// # bloc.add_entry(a.id(), "q", a.id(), "T", 2.0).unwrap();
    /// # bloc.add_entry(a.id(), "q", b.id(), "T", -1.0).unwrap();
    /// # bloc.add_entry(b.id(), "q", a.id(), "T", -1.0).unwrap();
    /// # bloc.add_entry(b.id(), "q", b.id(), "T", 2.0).unwrap();
    /// // nodes of the row support × dual variables.
    /// assert_eq!(bloc.n_rows(), 2);
    /// ```
    pub fn n_rows(&self) -> usize {
        self.coo.nrows()
    }

    /// Number of column DOFs = `n_col_nodes × n_primal_vars`.
    ///
    /// ```
    /// # use pyrucast::aggregate::Aggregate;
    /// # use pyrucast::atoms::{ElementType, Node};
    /// # use pyrucast::containers::matrix::{DofOrdering, SubMatrix, Symmetry};
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # use pyrucast::ops::mesh;
    /// # let coords = Handle::new(Coords::new(1).unwrap());
    /// # let a = Node::create_in(coords.clone(), &[0.0]).unwrap();
    /// # let b = Node::create_in(coords.clone(), &[1.0]).unwrap();
    /// # let support = mesh::poi1_from_nodes(&[a.clone(), b.clone()]).unwrap().get(0).unwrap();
    /// # let mut bloc = SubMatrix::new(
    /// #     support.clone(), support.clone(), vec!["q".into()], vec!["T".into()],
    /// #     DofOrdering::NodesThenVars, Symmetry::Full).unwrap();
    /// # bloc.add_entry(a.id(), "q", a.id(), "T", 2.0).unwrap();
    /// # bloc.add_entry(a.id(), "q", b.id(), "T", -1.0).unwrap();
    /// # bloc.add_entry(b.id(), "q", a.id(), "T", -1.0).unwrap();
    /// # bloc.add_entry(b.id(), "q", b.id(), "T", 2.0).unwrap();
    /// assert_eq!(bloc.n_cols(), 2);
    /// ```
    pub fn n_cols(&self) -> usize {
        self.coo.ncols()
    }

    /// Number of COO triplets stored (counting duplicates at the same
    /// `(row, col)`).
    ///
    /// ```
    /// # use pyrucast::aggregate::Aggregate;
    /// # use pyrucast::atoms::{ElementType, Node};
    /// # use pyrucast::containers::matrix::{DofOrdering, SubMatrix, Symmetry};
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # use pyrucast::ops::mesh;
    /// # let coords = Handle::new(Coords::new(1).unwrap());
    /// # let a = Node::create_in(coords.clone(), &[0.0]).unwrap();
    /// # let b = Node::create_in(coords.clone(), &[1.0]).unwrap();
    /// # let support = mesh::poi1_from_nodes(&[a.clone(), b.clone()]).unwrap().get(0).unwrap();
    /// # let mut bloc = SubMatrix::new(
    /// #     support.clone(), support.clone(), vec!["q".into()], vec!["T".into()],
    /// #     DofOrdering::NodesThenVars, Symmetry::Full).unwrap();
    /// # bloc.add_entry(a.id(), "q", a.id(), "T", 2.0).unwrap();
    /// # bloc.add_entry(a.id(), "q", b.id(), "T", -1.0).unwrap();
    /// # bloc.add_entry(b.id(), "q", a.id(), "T", -1.0).unwrap();
    /// # bloc.add_entry(b.id(), "q", b.id(), "T", 2.0).unwrap();
    /// assert_eq!(bloc.entry_count(), 4); // the four `add_entry` of the setup
    /// ```
    pub fn entry_count(&self) -> usize {
        self.coo.nnz()
    }

    /// Heap bytes this block holds, estimated: its COO entries, each a row
    /// index, a column index and a value.
    ///
    /// What it leaves out: the supports and the variable names, which are
    /// shared with the objects the block was built from — counting them here
    /// would count them once per block. A *computed* block stores no entry at
    /// all, so it answers `0`: its values are born at assembly time and live in
    /// the global CSR ([`Matrix::memory_bytes`]).
    ///
    /// ```
    /// # use pyrucast::aggregate::Aggregate;
    /// # use pyrucast::atoms::Node;
    /// # use pyrucast::containers::matrix::{DofOrdering, SubMatrix, Symmetry};
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # use pyrucast::ops::mesh;
    /// # let coords = Handle::new(Coords::new(1).unwrap());
    /// # let a = Node::create_in(coords.clone(), &[0.0]).unwrap();
    /// # let b = Node::create_in(coords.clone(), &[1.0]).unwrap();
    /// # let support = mesh::poi1_from_nodes(&[a.clone(), b.clone()]).unwrap().get(0).unwrap();
    /// # let mut bloc = SubMatrix::new(
    /// #     support.clone(), support.clone(), vec!["q".into()], vec!["T".into()],
    /// #     DofOrdering::NodesThenVars, Symmetry::Full).unwrap();
    /// let vide = bloc.memory_bytes();
    /// bloc.add_entry(a.id(), "q", b.id(), "T", -1.0)?;
    /// // One more entry: an index, an index and a value.
    /// assert_eq!(bloc.memory_bytes(), vide + 24);
    /// # Ok::<(), pyrucast::PyrucastError>(())
    /// ```
    pub fn memory_bytes(&self) -> usize {
        self.coo.nnz() * (2 * std::mem::size_of::<usize>() + std::mem::size_of::<f64>())
    }

    /// Row variable names (dual variables).
    ///
    /// ```
    /// # use pyrucast::aggregate::Aggregate;
    /// # use pyrucast::atoms::{ElementType, Node};
    /// # use pyrucast::containers::matrix::{DofOrdering, SubMatrix, Symmetry};
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # use pyrucast::ops::mesh;
    /// # let coords = Handle::new(Coords::new(1).unwrap());
    /// # let a = Node::create_in(coords.clone(), &[0.0]).unwrap();
    /// # let b = Node::create_in(coords.clone(), &[1.0]).unwrap();
    /// # let support = mesh::poi1_from_nodes(&[a.clone(), b.clone()]).unwrap().get(0).unwrap();
    /// # let mut bloc = SubMatrix::new(
    /// #     support.clone(), support.clone(), vec!["q".into()], vec!["T".into()],
    /// #     DofOrdering::NodesThenVars, Symmetry::Full).unwrap();
    /// # bloc.add_entry(a.id(), "q", a.id(), "T", 2.0).unwrap();
    /// # bloc.add_entry(a.id(), "q", b.id(), "T", -1.0).unwrap();
    /// # bloc.add_entry(b.id(), "q", a.id(), "T", -1.0).unwrap();
    /// # bloc.add_entry(b.id(), "q", b.id(), "T", 2.0).unwrap();
    /// assert_eq!(bloc.dual_vars(), &["q".to_string()]); // the rows
    /// ```
    pub fn dual_vars(&self) -> &[String] {
        &self.dual_vars
    }

    /// Column variable names (primal variables).
    ///
    /// ```
    /// # use pyrucast::aggregate::Aggregate;
    /// # use pyrucast::atoms::{ElementType, Node};
    /// # use pyrucast::containers::matrix::{DofOrdering, SubMatrix, Symmetry};
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # use pyrucast::ops::mesh;
    /// # let coords = Handle::new(Coords::new(1).unwrap());
    /// # let a = Node::create_in(coords.clone(), &[0.0]).unwrap();
    /// # let b = Node::create_in(coords.clone(), &[1.0]).unwrap();
    /// # let support = mesh::poi1_from_nodes(&[a.clone(), b.clone()]).unwrap().get(0).unwrap();
    /// # let mut bloc = SubMatrix::new(
    /// #     support.clone(), support.clone(), vec!["q".into()], vec!["T".into()],
    /// #     DofOrdering::NodesThenVars, Symmetry::Full).unwrap();
    /// # bloc.add_entry(a.id(), "q", a.id(), "T", 2.0).unwrap();
    /// # bloc.add_entry(a.id(), "q", b.id(), "T", -1.0).unwrap();
    /// # bloc.add_entry(b.id(), "q", a.id(), "T", -1.0).unwrap();
    /// # bloc.add_entry(b.id(), "q", b.id(), "T", 2.0).unwrap();
    /// assert_eq!(bloc.primal_vars(), &["T".to_string()]); // the columns
    /// ```
    pub fn primal_vars(&self) -> &[String] {
        &self.primal_vars
    }

    /// DOF ordering strategy.
    ///
    /// ```
    /// # use pyrucast::aggregate::Aggregate;
    /// # use pyrucast::atoms::{ElementType, Node};
    /// # use pyrucast::containers::matrix::{DofOrdering, SubMatrix, Symmetry};
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # use pyrucast::ops::mesh;
    /// # let coords = Handle::new(Coords::new(1).unwrap());
    /// # let a = Node::create_in(coords.clone(), &[0.0]).unwrap();
    /// # let b = Node::create_in(coords.clone(), &[1.0]).unwrap();
    /// # let support = mesh::poi1_from_nodes(&[a.clone(), b.clone()]).unwrap().get(0).unwrap();
    /// # let mut bloc = SubMatrix::new(
    /// #     support.clone(), support.clone(), vec!["q".into()], vec!["T".into()],
    /// #     DofOrdering::NodesThenVars, Symmetry::Full).unwrap();
    /// # bloc.add_entry(a.id(), "q", a.id(), "T", 2.0).unwrap();
    /// # bloc.add_entry(a.id(), "q", b.id(), "T", -1.0).unwrap();
    /// # bloc.add_entry(b.id(), "q", a.id(), "T", -1.0).unwrap();
    /// # bloc.add_entry(b.id(), "q", b.id(), "T", 2.0).unwrap();
    /// // The DOF ordering inside the block: nodes first, or variables first.
    /// assert_eq!(bloc.ordering(), DofOrdering::NodesThenVars);
    /// ```
    pub fn ordering(&self) -> DofOrdering {
        self.ordering
    }

    /// Handle to the row-support POI1 sub-mesh.
    ///
    /// ```
    /// # use pyrucast::aggregate::Aggregate;
    /// # use pyrucast::atoms::{ElementType, Node};
    /// # use pyrucast::containers::matrix::{DofOrdering, Matrix, SubMatrix, Symmetry};
    /// # use pyrucast::containers::mesh::SubMesh;
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # let coords = Handle::new(Coords::new(1).unwrap());
    /// # let a = Node::create_in(coords.clone(), &[0.0]).unwrap();
    /// # let b = Node::create_in(coords.clone(), &[1.0]).unwrap();
    /// # let support = {
    /// #     let mut sm = SubMesh::new(coords.clone(), ElementType::POI1);
    /// #     sm.add_cell(&[a.id()]).unwrap();
    /// #     sm.add_cell(&[b.id()]).unwrap();
    /// #     Handle::new(sm)
    /// # };
    /// # let bloc = || {
    /// #     let mut z = SubMatrix::new(
    /// #         support.clone(), support.clone(), vec!["q".into()], vec!["T".into()],
    /// #         DofOrdering::NodesThenVars, Symmetry::Full).unwrap();
    /// #     z.add_entry(a.id(), "q", a.id(), "T", 2.0).unwrap();
    /// #     z.add_entry(a.id(), "q", b.id(), "T", -1.0).unwrap();
    /// #     z.add_entry(b.id(), "q", a.id(), "T", -1.0).unwrap();
    /// #     z.add_entry(b.id(), "q", b.id(), "T", 2.0).unwrap();
    /// #     z
    /// # };
    /// # use pyrucast::handle::Handle as H;
    /// // The **row** support — the dual variables live there.
    /// assert!(H::same_object(bloc().row_support(), &support));
    /// # Ok::<(), pyrucast::PyrucastError>(())
    /// ```
    pub fn row_support(&self) -> &Handle<SubMesh> {
        &self.row_support
    }

    /// Handle to the col-support POI1 sub-mesh.
    ///
    /// ```
    /// # use pyrucast::aggregate::Aggregate;
    /// # use pyrucast::atoms::{ElementType, Node};
    /// # use pyrucast::containers::matrix::{DofOrdering, Matrix, SubMatrix, Symmetry};
    /// # use pyrucast::containers::mesh::SubMesh;
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # let coords = Handle::new(Coords::new(1).unwrap());
    /// # let a = Node::create_in(coords.clone(), &[0.0]).unwrap();
    /// # let b = Node::create_in(coords.clone(), &[1.0]).unwrap();
    /// # let support = {
    /// #     let mut sm = SubMesh::new(coords.clone(), ElementType::POI1);
    /// #     sm.add_cell(&[a.id()]).unwrap();
    /// #     sm.add_cell(&[b.id()]).unwrap();
    /// #     Handle::new(sm)
    /// # };
    /// # let bloc = || {
    /// #     let mut z = SubMatrix::new(
    /// #         support.clone(), support.clone(), vec!["q".into()], vec!["T".into()],
    /// #         DofOrdering::NodesThenVars, Symmetry::Full).unwrap();
    /// #     z.add_entry(a.id(), "q", a.id(), "T", 2.0).unwrap();
    /// #     z.add_entry(a.id(), "q", b.id(), "T", -1.0).unwrap();
    /// #     z.add_entry(b.id(), "q", a.id(), "T", -1.0).unwrap();
    /// #     z.add_entry(b.id(), "q", b.id(), "T", 2.0).unwrap();
    /// #     z
    /// # };
    /// # use pyrucast::handle::Handle as H;
    /// // The **column** one. It differs from the former as soon as the block
    /// // couples two meshes — a Lagrange block, an interface law.
    /// assert!(H::same_object(bloc().col_support(), &support));
    /// # Ok::<(), pyrucast::PyrucastError>(())
    /// ```
    pub fn col_support(&self) -> &Handle<SubMesh> {
        &self.col_support
    }

    /// Union of `dual_vars` and `primal_vars`, in that order, without
    /// duplicates.
    ///
    /// ```
    /// # use pyrucast::aggregate::Aggregate;
    /// # use pyrucast::atoms::{ElementType, Node};
    /// # use pyrucast::containers::matrix::{DofOrdering, SubMatrix, Symmetry};
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # use pyrucast::ops::mesh;
    /// # let coords = Handle::new(Coords::new(1).unwrap());
    /// # let a = Node::create_in(coords.clone(), &[0.0]).unwrap();
    /// # let b = Node::create_in(coords.clone(), &[1.0]).unwrap();
    /// # let support = mesh::poi1_from_nodes(&[a.clone(), b.clone()]).unwrap().get(0).unwrap();
    /// # let mut bloc = SubMatrix::new(
    /// #     support.clone(), support.clone(), vec!["q".into()], vec!["T".into()],
    /// #     DofOrdering::NodesThenVars, Symmetry::Full).unwrap();
    /// # bloc.add_entry(a.id(), "q", a.id(), "T", 2.0).unwrap();
    /// # bloc.add_entry(a.id(), "q", b.id(), "T", -1.0).unwrap();
    /// # bloc.add_entry(b.id(), "q", a.id(), "T", -1.0).unwrap();
    /// # bloc.add_entry(b.id(), "q", b.id(), "T", 2.0).unwrap();
    /// // The union of both sets, deduplicated.
    /// assert_eq!(bloc.field_names(), vec!["q".to_string(), "T".to_string()]);
    /// ```
    pub fn field_names(&self) -> Vec<String> {
        let mut out = self.dual_vars.clone();
        for pv in &self.primal_vars {
            if !out.contains(pv) {
                out.push(pv.clone());
            }
        }
        out
    }

    /// All row DOFs in matrix-row order: `(NodeId, var_name)` for each
    /// row index `0..n_rows`.
    ///
    /// ```
    /// # use pyrucast::aggregate::Aggregate;
    /// # use pyrucast::atoms::{ElementType, Node};
    /// # use pyrucast::containers::matrix::{DofOrdering, SubMatrix, Symmetry};
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # use pyrucast::ops::mesh;
    /// # let coords = Handle::new(Coords::new(1).unwrap());
    /// # let a = Node::create_in(coords.clone(), &[0.0]).unwrap();
    /// # let b = Node::create_in(coords.clone(), &[1.0]).unwrap();
    /// # let support = mesh::poi1_from_nodes(&[a.clone(), b.clone()]).unwrap().get(0).unwrap();
    /// # let mut bloc = SubMatrix::new(
    /// #     support.clone(), support.clone(), vec!["q".into()], vec!["T".into()],
    /// #     DofOrdering::NodesThenVars, Symmetry::Full).unwrap();
    /// # bloc.add_entry(a.id(), "q", a.id(), "T", 2.0).unwrap();
    /// # bloc.add_entry(a.id(), "q", b.id(), "T", -1.0).unwrap();
    /// # bloc.add_entry(b.id(), "q", a.id(), "T", -1.0).unwrap();
    /// # bloc.add_entry(b.id(), "q", b.id(), "T", 2.0).unwrap();
    /// let rows = bloc.row_dofs();
    /// assert_eq!(rows.len(), bloc.n_rows());
    /// assert_eq!(rows[0], (a.id(), "q".to_string()));
    /// ```
    pub fn row_dofs(&self) -> Vec<(NodeId, String)> {
        self.row_dofs_with(&self.row_support.read())
    }

    /// [`row_dofs`](Self::row_dofs) reading a support guard the caller already
    /// holds — the zero-copy form (see `book/src/developper/parallelisme.md`).
    pub(crate) fn row_dofs_with(&self, row_support: &SubMesh) -> Vec<(NodeId, String)> {
        let nodes = row_support.connectivity();
        let n_nodes = nodes.len();
        let n_vars = self.dual_vars.len();
        (0..self.coo.nrows())
            .map(|i| {
                let (nl, vi) = self.ordering.from_index(i, n_nodes, n_vars);
                (nodes[nl], self.dual_vars[vi].clone())
            })
            .collect()
    }

    /// All column DOFs in matrix-column order: `(NodeId, var_name)` for
    /// each column index `0..n_cols`.
    ///
    /// ```
    /// # use pyrucast::aggregate::Aggregate;
    /// # use pyrucast::atoms::{ElementType, Node};
    /// # use pyrucast::containers::matrix::{DofOrdering, SubMatrix, Symmetry};
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # use pyrucast::ops::mesh;
    /// # let coords = Handle::new(Coords::new(1).unwrap());
    /// # let a = Node::create_in(coords.clone(), &[0.0]).unwrap();
    /// # let b = Node::create_in(coords.clone(), &[1.0]).unwrap();
    /// # let support = mesh::poi1_from_nodes(&[a.clone(), b.clone()]).unwrap().get(0).unwrap();
    /// # let mut bloc = SubMatrix::new(
    /// #     support.clone(), support.clone(), vec!["q".into()], vec!["T".into()],
    /// #     DofOrdering::NodesThenVars, Symmetry::Full).unwrap();
    /// # bloc.add_entry(a.id(), "q", a.id(), "T", 2.0).unwrap();
    /// # bloc.add_entry(a.id(), "q", b.id(), "T", -1.0).unwrap();
    /// # bloc.add_entry(b.id(), "q", a.id(), "T", -1.0).unwrap();
    /// # bloc.add_entry(b.id(), "q", b.id(), "T", 2.0).unwrap();
    /// assert_eq!(bloc.col_dofs()[0], (a.id(), "T".to_string()));
    /// ```
    pub fn col_dofs(&self) -> Vec<(NodeId, String)> {
        self.col_dofs_with(&self.col_support.read())
    }

    /// [`col_dofs`](Self::col_dofs) reading a support guard the caller already
    /// holds.
    pub(crate) fn col_dofs_with(&self, col_support: &SubMesh) -> Vec<(NodeId, String)> {
        let nodes = col_support.connectivity();
        let n_nodes = nodes.len();
        let n_vars = self.primal_vars.len();
        (0..self.coo.ncols())
            .map(|i| {
                let (nl, vi) = self.ordering.from_index(i, n_nodes, n_vars);
                (nodes[nl], self.primal_vars[vi].clone())
            })
            .collect()
    }

    /// Row DOFs as packed [`DofKey`]s, in the same order as [`row_dofs`] —
    /// the allocation-free twin the assembler numbers with.
    ///
    /// `slot_of` names each variable by its index in the aggregate's table
    /// ([`Matrix::dof_vars`]); it is resolved **once per block**, so no DOF ever
    /// touches a string.
    pub(crate) fn row_dof_keys(&self, slot_of: &HashMap<String, u32>) -> Vec<DofKey> {
        self.row_dof_keys_with(&self.row_support.read(), slot_of)
    }

    /// [`row_dof_keys`](Self::row_dof_keys) reading a support guard the caller
    /// already holds — the zero-copy form (see `book/src/developper/parallelisme.md`).
    pub(crate) fn row_dof_keys_with(
        &self,
        row_support: &SubMesh,
        slot_of: &HashMap<String, u32>,
    ) -> Vec<DofKey> {
        Self::keys(
            row_support.connectivity(),
            &self.var_slots(&self.dual_vars, slot_of),
            self.ordering,
            self.coo.nrows(),
        )
    }

    /// Column DOFs as packed [`DofKey`]s — the column twin of
    /// [`row_dof_keys`](Self::row_dof_keys).
    pub(crate) fn col_dof_keys(&self, slot_of: &HashMap<String, u32>) -> Vec<DofKey> {
        self.col_dof_keys_with(&self.col_support.read(), slot_of)
    }

    /// [`col_dof_keys`](Self::col_dof_keys) reading a support guard the caller
    /// already holds.
    pub(crate) fn col_dof_keys_with(
        &self,
        col_support: &SubMesh,
        slot_of: &HashMap<String, u32>,
    ) -> Vec<DofKey> {
        Self::keys(
            col_support.connectivity(),
            &self.var_slots(&self.primal_vars, slot_of),
            self.ordering,
            self.coo.ncols(),
        )
    }

    /// This block's variable names as slots in the aggregate's table.
    ///
    /// Infallible by construction: `slot_of` is always built from the
    /// aggregate's own [`field_names`](Matrix::field_names), which is the union
    /// of every block's dual and primal variables — so a block looks its own
    /// names up in a table that was made to contain them. A miss would mean the
    /// caller built the table from something else, which is a bug here and not
    /// a condition a user can produce.
    fn var_slots(&self, vars: &[String], slot_of: &HashMap<String, u32>) -> Vec<u32> {
        vars.iter()
            .map(|v| {
                *slot_of.get(v).unwrap_or_else(|| {
                    panic!("variable '{v}' is absent from the matrix name table")
                })
            })
            .collect()
    }

    /// `n` DOF keys in matrix order, from a node list and its variables' slots.
    fn keys(nodes: &[NodeId], slots: &[u32], ordering: DofOrdering, n: usize) -> Vec<DofKey> {
        let (n_nodes, n_vars) = (nodes.len(), slots.len());
        (0..n)
            .map(|i| {
                let (nl, vi) = ordering.from_index(i, n_nodes, n_vars);
                dof_key(nodes[nl], slots[vi])
            })
            .collect()
    }

    /// Append an entry at `(row_node, row_var) × (col_node, col_var)`.
    ///
    /// Returns an error if either `row_node` / `col_node` is not in its
    /// respective support, or if the variable name is not in the
    /// `dual_vars` / `primal_vars` list.  Repeated calls at the same
    /// `(row, col)` accumulate.
    ///
    /// ```
    /// # use pyrucast::aggregate::Aggregate;
    /// # use pyrucast::atoms::{ElementType, Node};
    /// # use pyrucast::containers::matrix::{DofOrdering, Matrix, SubMatrix, Symmetry};
    /// # use pyrucast::containers::mesh::SubMesh;
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # let coords = Handle::new(Coords::new(1).unwrap());
    /// # let a = Node::create_in(coords.clone(), &[0.0]).unwrap();
    /// # let b = Node::create_in(coords.clone(), &[1.0]).unwrap();
    /// # let support = {
    /// #     let mut sm = SubMesh::new(coords.clone(), ElementType::POI1);
    /// #     sm.add_cell(&[a.id()]).unwrap();
    /// #     sm.add_cell(&[b.id()]).unwrap();
    /// #     Handle::new(sm)
    /// # };
    /// # let bloc = || {
    /// #     let mut z = SubMatrix::new(
    /// #         support.clone(), support.clone(), vec!["q".into()], vec!["T".into()],
    /// #         DofOrdering::NodesThenVars, Symmetry::Full).unwrap();
    /// #     z.add_entry(a.id(), "q", a.id(), "T", 2.0).unwrap();
    /// #     z.add_entry(a.id(), "q", b.id(), "T", -1.0).unwrap();
    /// #     z.add_entry(b.id(), "q", a.id(), "T", -1.0).unwrap();
    /// #     z.add_entry(b.id(), "q", b.id(), "T", 2.0).unwrap();
    /// #     z
    /// # };
    /// let mut z = SubMatrix::new(
    ///     support.clone(), support.clone(), vec!["q".into()], vec!["T".into()],
    ///     DofOrdering::NodesThenVars, Symmetry::Full)?;
    /// // Two calls at the same place **accumulate** — that is what lets the
    /// // assembly add cell by cell without reading anything back.
    /// z.add_entry(a.id(), "q", a.id(), "T", 1.0)?;
    /// z.add_entry(a.id(), "q", a.id(), "T", 1.0)?;
    /// assert_eq!(z.get(a.id(), "q", a.id(), "T").unwrap(), 2.0);
    /// // A node outside the support, or an undeclared variable, is an error.
    /// assert!(z.add_entry(a.id(), "f_x", a.id(), "T", 1.0).is_err());
    /// # Ok::<(), pyrucast::PyrucastError>(())
    /// ```
    pub fn add_entry(
        &mut self,
        row_node: NodeId,
        row_var: &str,
        col_node: NodeId,
        col_var: &str,
        value: f64,
    ) -> Result<()> {
        // The supports' own `NodeId → position` tables, borrowed in place. Rows
        // and columns usually share one handle, so ask that lock only once.
        // The refusals (computed or sealed block) live in `add_entry_with`,
        // tested once here rather than twice.
        let (row_g, col_g) = self.support_guards();
        let row = &row_g;
        let col = col_g.as_deref().unwrap_or(&row_g);
        self.add_entry_with(row, col, row_node, row_var, col_node, col_var, value)
    }

    /// [`add_entry`](Self::add_entry) reading support guards the caller already
    /// holds — the zero-copy form (see `book/src/developper/parallelisme.md`).
    /// Pass the same reference twice for a square block.
    ///
    /// A caller filling a block in a loop should hold the guards once and use
    /// this, rather than let every entry re-lock the supports.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn add_entry_with(
        &mut self,
        row_support: &SubMesh,
        col_support: &SubMesh,
        row_node: NodeId,
        row_var: &str,
        col_node: NodeId,
        col_var: &str,
        value: f64,
    ) -> Result<()> {
        if self.recipe.is_some() || self.sealed {
            return Err(PyrucastError::Message(if self.sealed {
                "add_entry: this block belongs to an assembled matrix, whose \
                 values were computed from its entries; write a block before \
                 assembling it, or build a new one"
                    .into()
            } else {
                "add_entry: this is a computed block (its values come from its \
                 recipe at assembly time); literal entries cannot be added"
                    .into()
            }));
        }
        let n_rn = row_support.connectivity().len();
        let n_dv = self.dual_vars.len();
        let n_cn = col_support.connectivity().len();
        let n_pv = self.primal_vars.len();

        let rnl = *row_support.node_index().get(&row_node).ok_or_else(|| {
            PyrucastError::Message(format!(
                "add_entry: row node {row_node:?} not in row_support"
            ))
        })?;
        let rvi = self
            .dual_vars
            .iter()
            .position(|v| v == row_var)
            .ok_or_else(|| {
                PyrucastError::Message(format!("add_entry: row var '{row_var}' not in dual_vars"))
            })?;
        let cnl = *col_support.node_index().get(&col_node).ok_or_else(|| {
            PyrucastError::Message(format!(
                "add_entry: col node {col_node:?} not in col_support"
            ))
        })?;
        let cvi = self
            .primal_vars
            .iter()
            .position(|v| v == col_var)
            .ok_or_else(|| {
                PyrucastError::Message(format!("add_entry: col var '{col_var}' not in primal_vars"))
            })?;

        let ri = self.ordering.to_index(rnl, rvi, n_rn, n_dv);
        let ci = self.ordering.to_index(cnl, cvi, n_cn, n_pv);
        self.coo.push(ri, ci, value);
        Ok(())
    }

    /// COO entries in **local** index form `(row, col, value)` — the block's own
    /// numbering. Used by the aggregate to scatter into the global matrix via a
    /// per-block translation table. **Not** scaled by [`SubMatrix::factor`]: the
    /// caller applies it (every consumer inside `containers`/`ops::matrix` does).
    ///
    /// ```
    /// # use pyrucast::aggregate::Aggregate;
    /// # use pyrucast::atoms::{ElementType, Node};
    /// # use pyrucast::containers::matrix::{DofOrdering, Matrix, SubMatrix, Symmetry};
    /// # use pyrucast::containers::mesh::SubMesh;
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # let coords = Handle::new(Coords::new(1).unwrap());
    /// # let a = Node::create_in(coords.clone(), &[0.0]).unwrap();
    /// # let b = Node::create_in(coords.clone(), &[1.0]).unwrap();
    /// # let support = {
    /// #     let mut sm = SubMesh::new(coords.clone(), ElementType::POI1);
    /// #     sm.add_cell(&[a.id()]).unwrap();
    /// #     sm.add_cell(&[b.id()]).unwrap();
    /// #     Handle::new(sm)
    /// # };
    /// # let bloc = || {
    /// #     let mut z = SubMatrix::new(
    /// #         support.clone(), support.clone(), vec!["q".into()], vec!["T".into()],
    /// #         DofOrdering::NodesThenVars, Symmetry::Full).unwrap();
    /// #     z.add_entry(a.id(), "q", a.id(), "T", 2.0).unwrap();
    /// #     z.add_entry(a.id(), "q", b.id(), "T", -1.0).unwrap();
    /// #     z.add_entry(b.id(), "q", a.id(), "T", -1.0).unwrap();
    /// #     z.add_entry(b.id(), "q", b.id(), "T", 2.0).unwrap();
    /// #     z
    /// # };
    /// // The entries in **local** numbering, as the aggregate
    /// // pours into the global matrix through its translation table.
    /// let z = bloc();
    /// let t: Vec<_> = z.local_triplets().collect();
    /// assert_eq!(t.len(), 4);
    /// assert_eq!(t[0], (0, 0, 2.0));
    /// // They do **not** carry the factor: the caller applies it.
    /// # Ok::<(), pyrucast::PyrucastError>(())
    /// ```
    pub fn local_triplets(&self) -> impl Iterator<Item = (usize, usize, f64)> + '_ {
        self.coo.triplet_iter().map(|(r, c, &v)| (r, c, v))
    }

    /// The block's COO as raw parallel slices `(rows, cols, values)`, in
    /// **local** index form. Same data as [`local_triplets`](Self::local_triplets)
    /// but indexable, so the aggregate can remap the entries in parallel. **Not**
    /// scaled by [`SubMatrix::factor`] — see [`local_triplets`](Self::local_triplets).
    ///
    /// ```
    /// # use pyrucast::aggregate::Aggregate;
    /// # use pyrucast::atoms::{ElementType, Node};
    /// # use pyrucast::containers::matrix::{DofOrdering, SubMatrix, Symmetry};
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # use pyrucast::ops::mesh;
    /// # let coords = Handle::new(Coords::new(1).unwrap());
    /// # let a = Node::create_in(coords.clone(), &[0.0]).unwrap();
    /// # let b = Node::create_in(coords.clone(), &[1.0]).unwrap();
    /// # let support = mesh::poi1_from_nodes(&[a.clone(), b.clone()]).unwrap().get(0).unwrap();
    /// # let mut bloc = SubMatrix::new(
    /// #     support.clone(), support.clone(), vec!["q".into()], vec!["T".into()],
    /// #     DofOrdering::NodesThenVars, Symmetry::Full).unwrap();
    /// # bloc.add_entry(a.id(), "q", a.id(), "T", 2.0).unwrap();
    /// # bloc.add_entry(a.id(), "q", b.id(), "T", -1.0).unwrap();
    /// # bloc.add_entry(b.id(), "q", a.id(), "T", -1.0).unwrap();
    /// # bloc.add_entry(b.id(), "q", b.id(), "T", 2.0).unwrap();
    /// // The three COO arrays **local** to the block, as the assembler
    /// // scatters into the global pattern.
    /// let (rows, cols, values) = bloc.local_coo_arrays();
    /// assert_eq!((rows.len(), cols.len(), values.len()), (4, 4, 4));
    /// ```
    pub fn local_coo_arrays(&self) -> (&[usize], &[usize], &[f64]) {
        (
            self.coo.row_indices(),
            self.coo.col_indices(),
            self.coo.values(),
        )
    }

    /// Handle to the `Coords` backing this block's row support (the col support
    /// shares it in any assembled system).
    ///
    /// ```
    /// # use pyrucast::aggregate::Aggregate;
    /// # use pyrucast::atoms::{ElementType, Node};
    /// # use pyrucast::containers::matrix::{DofOrdering, SubMatrix, Symmetry};
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # use pyrucast::ops::mesh;
    /// # let coords = Handle::new(Coords::new(1).unwrap());
    /// # let a = Node::create_in(coords.clone(), &[0.0]).unwrap();
    /// # let b = Node::create_in(coords.clone(), &[1.0]).unwrap();
    /// # let support = mesh::poi1_from_nodes(&[a.clone(), b.clone()]).unwrap().get(0).unwrap();
    /// # let mut bloc = SubMatrix::new(
    /// #     support.clone(), support.clone(), vec!["q".into()], vec!["T".into()],
    /// #     DofOrdering::NodesThenVars, Symmetry::Full).unwrap();
    /// # bloc.add_entry(a.id(), "q", a.id(), "T", 2.0).unwrap();
    /// # bloc.add_entry(a.id(), "q", b.id(), "T", -1.0).unwrap();
    /// # bloc.add_entry(b.id(), "q", a.id(), "T", -1.0).unwrap();
    /// # bloc.add_entry(b.id(), "q", b.id(), "T", 2.0).unwrap();
    /// # use pyrucast::handle::Handle as H;
    /// assert!(H::same_object(&bloc.coords(), &coords));
    /// ```
    pub fn coords(&self) -> Handle<Coords> {
        self.row_support.read().coords()
    }

    /// Sum of all entries at `(row_node, row_var) × (col_node, col_var)`.
    /// Returns `0.0` if the DOF pair is unknown or has no entry.
    ///
    /// **Errors**: a computed block holds no value — its values exist only in
    /// the assembled [`Matrix`] it belongs to.
    ///
    /// ```
    /// # use pyrucast::aggregate::Aggregate;
    /// # use pyrucast::atoms::{ElementType, Node};
    /// # use pyrucast::containers::matrix::{DofOrdering, SubMatrix, Symmetry};
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # use pyrucast::ops::mesh;
    /// # let coords = Handle::new(Coords::new(1).unwrap());
    /// # let a = Node::create_in(coords.clone(), &[0.0]).unwrap();
    /// # let b = Node::create_in(coords.clone(), &[1.0]).unwrap();
    /// # let support = mesh::poi1_from_nodes(&[a.clone(), b.clone()]).unwrap().get(0).unwrap();
    /// # let mut bloc = SubMatrix::new(
    /// #     support.clone(), support.clone(), vec!["q".into()], vec!["T".into()],
    /// #     DofOrdering::NodesThenVars, Symmetry::Full).unwrap();
    /// # bloc.add_entry(a.id(), "q", a.id(), "T", 2.0).unwrap();
    /// # bloc.add_entry(a.id(), "q", b.id(), "T", -1.0).unwrap();
    /// # bloc.add_entry(b.id(), "q", a.id(), "T", -1.0).unwrap();
    /// # bloc.add_entry(b.id(), "q", b.id(), "T", 2.0).unwrap();
    /// assert_eq!(bloc.get(a.id(), "q", b.id(), "T")?, -1.0);
    /// // An absent coordinate returns **zero**, not an error: reading
    /// // a sparse block does not tell "zero" from "outside the pattern".
    /// assert_eq!(bloc.get(a.id(), "q", a.id(), "absent")?, 0.0);
    /// # Ok::<(), pyrucast::PyrucastError>(())
    /// ```
    pub fn get(
        &self,
        row_node: NodeId,
        row_var: &str,
        col_node: NodeId,
        col_var: &str,
    ) -> Result<f64> {
        self.check_has_values("get")?;
        let (row_g, col_g) = self.support_guards();
        Ok(self.get_with(
            &row_g,
            col_g.as_deref().unwrap_or(&row_g),
            row_node,
            row_var,
            col_node,
            col_var,
        ))
    }

    /// Refuse a value read on a computed block, whose values exist only in the
    /// assembled [`Matrix`] it belongs to. Every reader of the stored values
    /// goes through here, so they all answer alike.
    fn check_has_values(&self, what: &str) -> Result<()> {
        if self.recipe.is_some() {
            return Err(PyrucastError::Message(format!(
                "SubMatrix::{what}: a computed block holds no value; read the \
                 assembled Matrix it belongs to"
            )));
        }
        Ok(())
    }

    /// Read guards on both supports, taking a **single** one when rows and
    /// columns share the handle — the square case every physics produces.
    /// Asking the same `RwLock` twice in one thread is what this avoids.
    fn support_guards(&self) -> (ReadGuard<SubMesh>, Option<ReadGuard<SubMesh>>) {
        let row = self.row_support.read();
        let col = if self.col_support.same_object(&self.row_support) {
            None
        } else {
            Some(self.col_support.read())
        };
        (row, col)
    }

    /// [`get`](Self::get) reading support guards the caller already holds — the
    /// zero-copy form (see `book/src/developper/parallelisme.md`). Pass the same
    /// reference twice when the block is square on one support.
    pub(crate) fn get_with(
        &self,
        row_support: &SubMesh,
        col_support: &SubMesh,
        row_node: NodeId,
        row_var: &str,
        col_node: NodeId,
        col_var: &str,
    ) -> f64 {
        let n_rn = row_support.connectivity().len();
        let n_dv = self.dual_vars.len();
        let n_cn = col_support.connectivity().len();
        let n_pv = self.primal_vars.len();

        // `node_index` is the support's own `NodeId → position` table, built
        // once and shared by every consumer — first occurrence wins, as the
        // linear `position` scan this replaces did.
        let rnl = match row_support.node_index().get(&row_node) {
            Some(&i) => i,
            None => return 0.0,
        };
        let rvi = match self.dual_vars.iter().position(|v| v == row_var) {
            Some(i) => i,
            None => return 0.0,
        };
        let cnl = match col_support.node_index().get(&col_node) {
            Some(&i) => i,
            None => return 0.0,
        };
        let cvi = match self.primal_vars.iter().position(|v| v == col_var) {
            Some(i) => i,
            None => return 0.0,
        };

        let ri = self.ordering.to_index(rnl, rvi, n_rn, n_dv);
        let ci = self.ordering.to_index(cnl, cvi, n_cn, n_pv);

        let raw: f64 = self
            .coo
            .row_indices()
            .iter()
            .zip(self.coo.col_indices())
            .zip(self.coo.values())
            .filter(|&((&r, &c), _)| r == ri && c == ci)
            .map(|(_, &v)| v)
            .sum();
        raw * self.factor
    }

    /// All COO triplets, in insertion order, with DOFs materialised as
    /// `(NodeId, var_name)` pairs.
    ///
    /// **Errors**: a computed block holds no value, as for [`get`](Self::get).
    ///
    /// ```
    /// # use pyrucast::aggregate::Aggregate;
    /// # use pyrucast::atoms::{ElementType, Node};
    /// # use pyrucast::containers::matrix::{DofOrdering, SubMatrix, Symmetry};
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # use pyrucast::ops::mesh;
    /// # let coords = Handle::new(Coords::new(1).unwrap());
    /// # let a = Node::create_in(coords.clone(), &[0.0]).unwrap();
    /// # let b = Node::create_in(coords.clone(), &[1.0]).unwrap();
    /// # let support = mesh::poi1_from_nodes(&[a.clone(), b.clone()]).unwrap().get(0).unwrap();
    /// # let mut bloc = SubMatrix::new(
    /// #     support.clone(), support.clone(), vec!["q".into()], vec!["T".into()],
    /// #     DofOrdering::NodesThenVars, Symmetry::Full).unwrap();
    /// # bloc.add_entry(a.id(), "q", a.id(), "T", 2.0).unwrap();
    /// # bloc.add_entry(a.id(), "q", b.id(), "T", -1.0).unwrap();
    /// # bloc.add_entry(b.id(), "q", a.id(), "T", -1.0).unwrap();
    /// # bloc.add_entry(b.id(), "q", b.id(), "T", 2.0).unwrap();
    /// // Insertion order preserved; variable names already resolved.
    /// assert_eq!(bloc.iter_entries()?.len(), 4);
    /// assert_eq!(bloc.iter_entries()?[0].4, 2.0);
    /// # Ok::<(), pyrucast::PyrucastError>(())
    /// ```
    pub fn iter_entries(&self) -> Result<Vec<MatrixEntry>> {
        self.check_has_values("iter_entries")?;
        let (row_g, col_g) = self.support_guards();
        Ok(self.iter_entries_with(&row_g, col_g.as_deref().unwrap_or(&row_g)))
    }

    /// [`iter_entries`](Self::iter_entries) reading support guards the caller
    /// already holds. Pass the same reference twice for a square block.
    pub(crate) fn iter_entries_with(
        &self,
        row_support: &SubMesh,
        col_support: &SubMesh,
    ) -> Vec<MatrixEntry> {
        let row_nodes = row_support.connectivity();
        let col_nodes = col_support.connectivity();
        let n_rn = row_nodes.len();
        let n_dv = self.dual_vars.len();
        let n_cn = col_nodes.len();
        let n_pv = self.primal_vars.len();

        self.coo
            .row_indices()
            .iter()
            .zip(self.coo.col_indices())
            .zip(self.coo.values())
            .map(|((&ri, &ci), &v)| {
                let (rnl, rvi) = self.ordering.from_index(ri, n_rn, n_dv);
                let (cnl, cvi) = self.ordering.from_index(ci, n_cn, n_pv);
                (
                    row_nodes[rnl],
                    self.dual_vars[rvi].clone(),
                    col_nodes[cnl],
                    self.primal_vars[cvi].clone(),
                    v * self.factor,
                )
            })
            .collect()
    }

    /// Materialise as a [`nalgebra::DMatrix<f64>`]. Entries at the same
    /// `(row, col)` are summed.
    ///
    /// **Errors**: a computed block holds no value, as for [`get`](Self::get).
    ///
    /// ```
    /// # use pyrucast::aggregate::Aggregate;
    /// # use pyrucast::atoms::{ElementType, Node};
    /// # use pyrucast::containers::matrix::{DofOrdering, SubMatrix, Symmetry};
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # use pyrucast::ops::mesh;
    /// # let coords = Handle::new(Coords::new(1).unwrap());
    /// # let a = Node::create_in(coords.clone(), &[0.0]).unwrap();
    /// # let b = Node::create_in(coords.clone(), &[1.0]).unwrap();
    /// # let support = mesh::poi1_from_nodes(&[a.clone(), b.clone()]).unwrap().get(0).unwrap();
    /// # let mut bloc = SubMatrix::new(
    /// #     support.clone(), support.clone(), vec!["q".into()], vec!["T".into()],
    /// #     DofOrdering::NodesThenVars, Symmetry::Full).unwrap();
    /// # bloc.add_entry(a.id(), "q", a.id(), "T", 2.0).unwrap();
    /// # bloc.add_entry(a.id(), "q", b.id(), "T", -1.0).unwrap();
    /// # bloc.add_entry(b.id(), "q", a.id(), "T", -1.0).unwrap();
    /// # bloc.add_entry(b.id(), "q", b.id(), "T", 2.0).unwrap();
    /// assert_eq!(bloc.to_dmatrix()?[(0, 1)], -1.0);
    /// # Ok::<(), pyrucast::PyrucastError>(())
    /// ```
    pub fn to_dmatrix(&self) -> Result<DMatrix<f64>> {
        self.check_has_values("to_dmatrix")?;
        Ok(self.values_dmatrix())
    }

    /// The stored values as a dense matrix, factor applied — what
    /// [`to_dmatrix`](Self::to_dmatrix) returns, and an empty grid for a
    /// computed block.
    fn values_dmatrix(&self) -> DMatrix<f64> {
        let nr = self.coo.nrows();
        let nc = self.coo.ncols();
        let mut out = DMatrix::<f64>::zeros(nr, nc);
        for ((&r, &c), &v) in self
            .coo
            .row_indices()
            .iter()
            .zip(self.coo.col_indices())
            .zip(self.coo.values())
        {
            out[(r, c)] += v * self.factor;
        }
        out
    }

    /// The internal COO matrix, with [`SubMatrix::factor`] baked in (cloned as-is
    /// when the factor is `1.0`, rebuilt with scaled values otherwise).
    ///
    /// **Errors**: a computed block holds no value, as for [`get`](Self::get).
    ///
    /// ```
    /// # use pyrucast::aggregate::Aggregate;
    /// # use pyrucast::atoms::{ElementType, Node};
    /// # use pyrucast::containers::matrix::{DofOrdering, SubMatrix, Symmetry};
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # use pyrucast::ops::mesh;
    /// # let coords = Handle::new(Coords::new(1).unwrap());
    /// # let a = Node::create_in(coords.clone(), &[0.0]).unwrap();
    /// # let b = Node::create_in(coords.clone(), &[1.0]).unwrap();
    /// # let support = mesh::poi1_from_nodes(&[a.clone(), b.clone()]).unwrap().get(0).unwrap();
    /// # let mut bloc = SubMatrix::new(
    /// #     support.clone(), support.clone(), vec!["q".into()], vec!["T".into()],
    /// #     DofOrdering::NodesThenVars, Symmetry::Full).unwrap();
    /// # bloc.add_entry(a.id(), "q", a.id(), "T", 2.0).unwrap();
    /// # bloc.add_entry(a.id(), "q", b.id(), "T", -1.0).unwrap();
    /// # bloc.add_entry(b.id(), "q", a.id(), "T", -1.0).unwrap();
    /// # bloc.add_entry(b.id(), "q", b.id(), "T", 2.0).unwrap();
    /// assert_eq!(bloc.to_coo()?.nnz(), 4);
    /// # Ok::<(), pyrucast::PyrucastError>(())
    /// ```
    pub fn to_coo(&self) -> Result<CooMatrix<f64>> {
        self.check_has_values("to_coo")?;
        if self.factor == 1.0 {
            return Ok(self.coo.clone());
        }
        let mut out = CooMatrix::new(self.coo.nrows(), self.coo.ncols());
        for (r, c, &v) in self.coo.triplet_iter() {
            out.push(r, c, v * self.factor);
        }
        Ok(out)
    }

    /// Convert this block to a [`nalgebra_sparse::CsrMatrix`] (factor applied).
    ///
    /// **Errors**: a computed block holds no value, as for [`get`](Self::get).
    ///
    /// ```
    /// # use pyrucast::aggregate::Aggregate;
    /// # use pyrucast::atoms::{ElementType, Node};
    /// # use pyrucast::containers::matrix::{DofOrdering, SubMatrix, Symmetry};
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # use pyrucast::ops::mesh;
    /// # let coords = Handle::new(Coords::new(1).unwrap());
    /// # let a = Node::create_in(coords.clone(), &[0.0]).unwrap();
    /// # let b = Node::create_in(coords.clone(), &[1.0]).unwrap();
    /// # let support = mesh::poi1_from_nodes(&[a.clone(), b.clone()]).unwrap().get(0).unwrap();
    /// # let mut bloc = SubMatrix::new(
    /// #     support.clone(), support.clone(), vec!["q".into()], vec!["T".into()],
    /// #     DofOrdering::NodesThenVars, Symmetry::Full).unwrap();
    /// # bloc.add_entry(a.id(), "q", a.id(), "T", 2.0).unwrap();
    /// # bloc.add_entry(a.id(), "q", b.id(), "T", -1.0).unwrap();
    /// # bloc.add_entry(b.id(), "q", a.id(), "T", -1.0).unwrap();
    /// # bloc.add_entry(b.id(), "q", b.id(), "T", 2.0).unwrap();
    /// assert_eq!(bloc.to_csr()?.nnz(), 4);
    /// # Ok::<(), pyrucast::PyrucastError>(())
    /// ```
    pub fn to_csr(&self) -> Result<CsrMatrix<f64>> {
        Ok(CsrMatrix::from(&self.to_coo()?))
    }

    /// Convert this block to a [`nalgebra_sparse::CscMatrix`] (factor applied).
    ///
    /// **Errors**: a computed block holds no value, as for [`get`](Self::get).
    ///
    /// ```
    /// # use pyrucast::aggregate::Aggregate;
    /// # use pyrucast::atoms::{ElementType, Node};
    /// # use pyrucast::containers::matrix::{DofOrdering, SubMatrix, Symmetry};
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # use pyrucast::ops::mesh;
    /// # let coords = Handle::new(Coords::new(1).unwrap());
    /// # let a = Node::create_in(coords.clone(), &[0.0]).unwrap();
    /// # let b = Node::create_in(coords.clone(), &[1.0]).unwrap();
    /// # let support = mesh::poi1_from_nodes(&[a.clone(), b.clone()]).unwrap().get(0).unwrap();
    /// # let mut bloc = SubMatrix::new(
    /// #     support.clone(), support.clone(), vec!["q".into()], vec!["T".into()],
    /// #     DofOrdering::NodesThenVars, Symmetry::Full).unwrap();
    /// # bloc.add_entry(a.id(), "q", a.id(), "T", 2.0).unwrap();
    /// # bloc.add_entry(a.id(), "q", b.id(), "T", -1.0).unwrap();
    /// # bloc.add_entry(b.id(), "q", a.id(), "T", -1.0).unwrap();
    /// # bloc.add_entry(b.id(), "q", b.id(), "T", 2.0).unwrap();
    /// assert_eq!(bloc.to_csc()?.nrows(), 2);
    /// # Ok::<(), pyrucast::PyrucastError>(())
    /// ```
    pub fn to_csc(&self) -> Result<CscMatrix<f64>> {
        Ok(CscMatrix::from(&self.to_coo()?))
    }
}

/// Reject a divisor that no matrix can survive.
///
/// A scalar operator yields the value type — as it does for every number in
/// `std` — so `Div<f64>` has no fallible form to return. A divisor that would
/// make every value non-finite therefore stops here, rather than seeding an
/// `inf` that surfaces as a `NaN` inside the solver several calls later. The
/// Python surface, where a zero can actually arrive from user data, raises
/// `ZeroDivisionError` instead (`crate::py::matrix`).
#[track_caller]
fn check_divisor(rhs: f64) -> f64 {
    assert!(
        rhs != 0.0 && rhs.is_finite(),
        "matrix division by {rhs}: every value of the result would be non-finite"
    );
    rhs
}

// ─── SubMatrix scalar operators ─────────────────────────────────────────────
//
// `blk * s` / `blk / s` / `-blk` only touch `factor` — never the stored `coo` —
// so they are zero-copy and work identically for a literal block (values live
// in `coo`) and a computed one (values don't exist until assembly evaluates the
// recipe). No `Add`/`Sub<f64>`: shifting a matrix by a constant has no physical
// meaning. Block **plus** block, on the other hand, is a sum of contributions
// and yields a two-block `Matrix` — see the aggregate operators.

impl std::ops::Mul<f64> for SubMatrix {
    type Output = SubMatrix;
    fn mul(mut self, rhs: f64) -> SubMatrix {
        self.factor *= rhs;
        self
    }
}

impl std::ops::Mul<f64> for &SubMatrix {
    type Output = SubMatrix;
    fn mul(self, rhs: f64) -> SubMatrix {
        self.clone() * rhs
    }
}

// Scalar on the left — `2.0 * blk` reads as the mathematics does. `f64` is a
// foreign type, so these live here rather than as a blanket impl.
impl std::ops::Mul<SubMatrix> for f64 {
    type Output = SubMatrix;
    fn mul(self, rhs: SubMatrix) -> SubMatrix {
        rhs * self
    }
}

impl std::ops::Mul<&SubMatrix> for f64 {
    type Output = SubMatrix;
    fn mul(self, rhs: &SubMatrix) -> SubMatrix {
        rhs * self
    }
}

impl std::ops::Div<f64> for SubMatrix {
    type Output = SubMatrix;
    #[track_caller]
    fn div(mut self, rhs: f64) -> SubMatrix {
        self.factor /= check_divisor(rhs);
        self
    }
}

impl std::ops::Div<f64> for &SubMatrix {
    type Output = SubMatrix;
    #[track_caller]
    fn div(self, rhs: f64) -> SubMatrix {
        self.clone() / rhs
    }
}

impl std::ops::Neg for SubMatrix {
    type Output = SubMatrix;
    fn neg(self) -> SubMatrix {
        self * -1.0
    }
}

impl std::ops::Neg for &SubMatrix {
    type Output = SubMatrix;
    fn neg(self) -> SubMatrix {
        self * -1.0
    }
}

/// `b` bytes, in the largest unit that keeps the number short — the estimates
/// of [`SubMatrix::memory_bytes`] and [`Matrix::memory_bytes`] are shown this
/// way, a raw byte count of a big matrix being unreadable.
fn human_bytes(b: usize) -> String {
    const UNITS: [&str; 5] = ["B", "kB", "MB", "GB", "TB"];
    let mut v = b as f64;
    let mut u = 0;
    while v >= 1024.0 && u + 1 < UNITS.len() {
        v /= 1024.0;
        u += 1;
    }
    if u == 0 {
        format!("{b} B")
    } else {
        format!("{v:.1} {}", UNITS[u])
    }
}

impl fmt::Debug for SubMatrix {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SubMatrix")
            .field("n_rows", &self.coo.nrows())
            .field("n_cols", &self.coo.ncols())
            .field("entries", &self.coo.nnz())
            .field(
                "memory",
                &crate::aggregate::Unquoted(&human_bytes(self.memory_bytes())),
            )
            .field("symmetry", &self.symmetry)
            .field("dual_vars", &self.dual_vars)
            .field("primal_vars", &self.primal_vars)
            .field("ordering", &self.ordering)
            .field("factor", &self.factor)
            .finish()
    }
}

impl fmt::Display for SubMatrix {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        // Literal blocks render exactly as before; computed blocks have no
        // stored entries, so report their recipe instead of an entry count.
        let entries: std::borrow::Cow<str> = if self.is_computed() {
            "computed (values from recipe)".into()
        } else {
            format!("{} entries", self.coo.nnz()).into()
        };
        let physics: std::borrow::Cow<str> = if self.physics.is_empty() {
            "".into()
        } else {
            let tags: Vec<&str> = self.physics.iter().map(|p| p.name()).collect();
            format!(", {}", tags.join("+")).into()
        };
        let factor: std::borrow::Cow<str> = if self.factor == 1.0 {
            "".into()
        } else {
            format!(", ×{}", self.factor).into()
        };
        write!(
            f,
            "SubMatrix: {} row(s) × {} col(s), {}{}{}{}",
            self.coo.nrows(),
            self.coo.ncols(),
            entries,
            if self.is_symmetric() {
                ", symmetric"
            } else {
                ""
            },
            physics,
            factor,
        )
    }
}

/// Format a DOF `(node, var)` pair as the grid label `(node,var)`.
fn dof_label((n, v): &NamedDof) -> String {
    format!("({n},{v})")
}

impl crate::dump::Dump for SubMatrix {
    fn render(&self, opts: &crate::dump::DumpOptions) -> String {
        // A computed block holds no values — show its structure, not a grid of
        // zeros. The recipe's handles identify its sub-model / FE subspace.
        if self.is_computed() {
            let recipe = self.recipe.as_ref().expect("is_computed ⇒ recipe");
            return format!(
                "{self}\n  recipe: submodel {:?}, fespaces {:?}{}\n  dual_vars: [{}]\n  primal_vars: [{}]",
                recipe.submodel,
                recipe.fespaces,
                recipe
                    .material
                    .as_ref()
                    .map(|m| format!(", material {m:?}"))
                    .unwrap_or_default(),
                self.dual_vars.join(", "),
                self.primal_vars.join(", "),
            );
        }
        let row_labels: Vec<String> = self.row_dofs().iter().map(dof_label).collect();
        let col_labels: Vec<String> = self.col_dofs().iter().map(dof_label).collect();
        // Row-major: the column-major storage of the transpose.
        let data = self.values_dmatrix().transpose().as_slice().to_vec();
        // What `Display` does not say — the DOF ordering decides how to read the
        // grid that follows, and the factor decides its values. Without this
        // line, the "content" level would teach less than the structure does.
        format!(
            "{self}\n  symmetry: {}, ordering: {:?}, factor: {:?}\n  dual_vars: [{}], primal_vars: [{}]\n{}",
            crate::named::Named::name(self.symmetry),
            self.ordering,
            self.factor,
            self.dual_vars.join(", "),
            self.primal_vars.join(", "),
            crate::dump::labeled_grid(&row_labels, &col_labels, &data, opts)
        )
    }
}

// ─── CooMatrix serde ───────────────────────────────────────────────────────

mod coo_serde {
    use nalgebra_sparse::CooMatrix;
    use serde::{Deserialize, Deserializer, Serialize, Serializer};

    #[derive(Serialize, Deserialize)]
    struct CooData {
        nrows: usize,
        ncols: usize,
        row_indices: Vec<usize>,
        col_indices: Vec<usize>,
        values: Vec<f64>,
    }

    pub fn serialize<S: Serializer>(
        coo: &CooMatrix<f64>,
        s: S,
    ) -> std::result::Result<S::Ok, S::Error> {
        CooData {
            nrows: coo.nrows(),
            ncols: coo.ncols(),
            row_indices: coo.row_indices().to_vec(),
            col_indices: coo.col_indices().to_vec(),
            values: coo.values().to_vec(),
        }
        .serialize(s)
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(
        d: D,
    ) -> std::result::Result<CooMatrix<f64>, D::Error> {
        let data = CooData::deserialize(d)?;
        let mut coo = CooMatrix::new(data.nrows, data.ncols);
        for ((r, c), v) in data
            .row_indices
            .into_iter()
            .zip(data.col_indices)
            .zip(data.values)
        {
            coo.push(r, c, v);
        }
        Ok(coo)
    }
}

// ─── Matrix (aggregate) ────────────────────────────────────────────────────

/// The assembled CSR, its **index arrays shared** with whatever produced them.
///
/// A `CsrMatrix` owns its three arrays: storing one here would copy the
/// sparsity out of the assembler's pattern, shared and kept by the model, at
/// every assembly. Only the values are new from one assembly to the next; the
/// offsets and the column indices are the pattern's, held by `Arc`. A
/// `CsrMatrix` is built on demand, where one is actually wanted.
pub(crate) struct AssembledCsr {
    pub(crate) row_offsets: std::sync::Arc<Vec<usize>>,
    pub(crate) col_indices: std::sync::Arc<Vec<usize>>,
    pub(crate) values: Vec<f64>,
    pub(crate) ncols: usize,
}

impl AssembledCsr {
    fn nrows(&self) -> usize {
        self.row_offsets.len().saturating_sub(1)
    }

    /// Slot of `(r, c)` in `values`, or `None` when the pattern has no such
    /// entry. The columns of a row are sorted, so this is a binary search.
    fn slot(&self, r: usize, c: usize) -> Option<usize> {
        let (lo, hi) = (*self.row_offsets.get(r)?, *self.row_offsets.get(r + 1)?);
        self.col_indices[lo..hi]
            .binary_search(&c)
            .ok()
            .map(|k| lo + k)
    }

    /// Every stored entry as `(row, col, value)`, in CSR order.
    fn triplets(&self) -> impl Iterator<Item = (usize, usize, f64)> + '_ {
        (0..self.nrows()).flat_map(move |r| {
            let (lo, hi) = (self.row_offsets[r], self.row_offsets[r + 1]);
            (lo..hi).map(move |k| (r, self.col_indices[k], self.values[k]))
        })
    }

    /// Materialise a `CsrMatrix` — the one place the index arrays are copied,
    /// and only for a caller that asked for that type.
    fn to_csr(&self) -> Result<CsrMatrix<f64>> {
        CsrMatrix::try_from_csr_data(
            self.nrows(),
            self.ncols,
            (*self.row_offsets).clone(),
            (*self.col_indices).clone(),
            self.values.clone(),
        )
        .map_err(|e| PyrucastError::Message(format!("to_csr: invalid CSR: {e}")))
    }
}

/// The values of an assembled matrix: DOF numbering + CSR.
///
/// The numbering is held as packed [`DofKey`]s over a shared name table, not as
/// a `Vec<(NodeId, String)>`: the materialised form is one `String` per
/// degree of freedom, rebuilt at every assembly, for a handful of distinct
/// names.
struct AssembledData {
    vars: std::sync::Arc<Vec<String>>,
    /// Shared with the pattern that produced them, like the sparsity beside
    /// them: the numbering is the pattern's, and an assembled matrix borrows it
    /// rather than copying eight bytes per degree of freedom out of it at every
    /// assembly — twice, rows and columns.
    row_keys: std::sync::Arc<Vec<DofKey>>,
    col_keys: std::sync::Arc<Vec<DofKey>>,
    csr: AssembledCsr,
}

impl AssembledData {
    /// `self + other`, value for value, over the union of their DOFs — the
    /// values of a sum of matrices, each taken as it was assembled.
    ///
    /// Two operands assembled on one pattern (two matrices of the same model)
    /// share its numbering and sparsity: their values add slot for slot, and
    /// the result shares the pattern too. Otherwise the DOFs are numbered as the
    /// blocks of both assembled together would be: `self`'s, then those only
    /// `other` has, in `other`'s order — sorted by the solver permutation `perm`
    /// when the coordinates carry one, as an assembly does, and as
    /// conjugate pairs when the sum is `conjugate` (symmetric). A DOF and its
    /// conjugate are both new or both known, so each side keeps its
    /// rank-for-rank conjugacy.
    fn sum(
        &self,
        other: &AssembledData,
        perm: Option<&[NodeId]>,
        conjugate: bool,
    ) -> AssembledData {
        use std::sync::Arc;
        if Arc::ptr_eq(&self.row_keys, &other.row_keys)
            && Arc::ptr_eq(&self.col_keys, &other.col_keys)
            && Arc::ptr_eq(&self.csr.row_offsets, &other.csr.row_offsets)
            && Arc::ptr_eq(&self.csr.col_indices, &other.csr.col_indices)
            && self.vars == other.vars
        {
            let values = self
                .csr
                .values
                .iter()
                .zip(&other.csr.values)
                .map(|(a, b)| a + b);
            return AssembledData {
                vars: self.vars.clone(),
                row_keys: self.row_keys.clone(),
                col_keys: self.col_keys.clone(),
                csr: AssembledCsr {
                    row_offsets: self.csr.row_offsets.clone(),
                    col_indices: self.csr.col_indices.clone(),
                    values: values.collect(),
                    ncols: self.csr.ncols,
                },
            };
        }
        // `other`'s names in the merged table: `self`'s first, then the new ones.
        let mut vars = (*self.vars).clone();
        let slot: Vec<u32> = other
            .vars
            .iter()
            .map(|name| match vars.iter().position(|v| v == name) {
                Some(i) => i as u32,
                None => {
                    vars.push(name.clone());
                    (vars.len() - 1) as u32
                }
            })
            .collect();
        let rekey = |k: DofKey| dof_key(dof_node(k), slot[dof_var(k) as usize]);
        let (rows, other_rows) = merged_order(&self.row_keys, &other.row_keys, rekey);
        let (cols, other_cols) = merged_order(&self.col_keys, &other.col_keys, rekey);
        // Where each merged rank lands once sorted by the permutation (stable,
        // so a node's variables keep their order), for both sides at once on a
        // symmetric sum: the conjugate shares the row's node.
        let sorted = |keys: &[DofKey], perm: &[NodeId]| -> Vec<usize> {
            let mut order: Vec<usize> = (0..keys.len()).collect();
            order.par_sort_by_key(|&i| perm[dof_node(keys[i]).0 as usize]);
            order
        };
        let (row_order, col_order): (Vec<usize>, Vec<usize>) = match perm {
            None => ((0..rows.len()).collect(), (0..cols.len()).collect()),
            Some(perm) if conjugate => {
                let order = sorted(&rows, perm);
                (order.clone(), order)
            }
            Some(perm) => (sorted(&rows, perm), sorted(&cols, perm)),
        };
        let landing = |order: &[usize]| -> Vec<usize> {
            let mut at = vec![0; order.len()];
            for (rank, &merged) in order.iter().enumerate() {
                at[merged] = rank;
            }
            at
        };
        let (row_at, col_at) = (landing(&row_order), landing(&col_order));
        let triplets: Vec<(usize, usize, f64)> = self
            .csr
            .triplets()
            .map(|(r, c, v)| (row_at[r], col_at[c], v))
            .chain(
                other
                    .csr
                    .triplets()
                    .map(|(r, c, v)| (row_at[other_rows[r]], col_at[other_cols[c]], v)),
            )
            .collect();
        let row_keys: Vec<DofKey> = row_order.iter().map(|&i| rows[i]).collect();
        let col_keys: Vec<DofKey> = col_order.iter().map(|&i| cols[i]).collect();
        let (row_offsets, col_indices, values) =
            csr_from_triplets_parallel(row_keys.len(), col_keys.len(), triplets);
        AssembledData {
            vars: Arc::new(vars),
            csr: AssembledCsr {
                row_offsets: Arc::new(row_offsets),
                col_indices: Arc::new(col_indices),
                values,
                ncols: col_keys.len(),
            },
            row_keys: Arc::new(row_keys),
            col_keys: Arc::new(col_keys),
        }
    }
}

/// `first`, then the keys of `second` (put through `rekey`) it lacks — and,
/// for each key of `second`, its rank in that order.
fn merged_order(
    first: &[DofKey],
    second: &[DofKey],
    rekey: impl Fn(DofKey) -> DofKey,
) -> (Vec<DofKey>, Vec<usize>) {
    let mut rank: HashMap<DofKey, usize> = first.iter().enumerate().map(|(i, &k)| (k, i)).collect();
    let mut order = first.to_vec();
    let landed = second
        .iter()
        .map(|&k| {
            let k = rekey(k);
            *rank.entry(k).or_insert_with(|| {
                order.push(k);
                order.len() - 1
            })
        })
        .collect();
    (order, landed)
}

/// Aggregate of [`SubMatrix`] blocks.
///
/// An assembler returns it assembled; a matrix put together from blocks
/// (`add_sub`, `|`, `filter`) gets its values from [`Matrix::assemble`]. The
/// readers of the assembled values (`to_csr`, `to_dmatrix`, `to_coo`,
/// `to_csc`, `mul_field`) and the solver return an error on a matrix without
/// values. `add_sub` clears the values.
///
/// ```
/// # use pyrucast::aggregate::Aggregate;
/// # use pyrucast::atoms::{ElementType, Node};
/// # use pyrucast::containers::matrix::{DofOrdering, Matrix, SubMatrix, Symmetry};
/// # use pyrucast::containers::mesh::SubMesh;
/// # use pyrucast::coords::Coords;
/// # use pyrucast::handle::Handle;
/// # let coords = Handle::new(Coords::new(1).unwrap());
/// # let a = Node::create_in(coords.clone(), &[0.0]).unwrap();
/// # let b = Node::create_in(coords.clone(), &[1.0]).unwrap();
/// # let support = {
/// #     let mut sm = SubMesh::new(coords.clone(), ElementType::POI1);
/// #     sm.add_cell(&[a.id()]).unwrap();
/// #     sm.add_cell(&[b.id()]).unwrap();
/// #     Handle::new(sm)
/// # };
/// # let mut bloc = SubMatrix::new(
/// #     support.clone(), support.clone(), vec!["q".into()], vec!["T".into()],
/// #     DofOrdering::NodesThenVars, Symmetry::Full).unwrap();
/// # bloc.add_entry(a.id(), "q", a.id(), "T", 2.0).unwrap();
/// # bloc.add_entry(b.id(), "q", b.id(), "T", 2.0).unwrap();
/// // The aggregate: blocks, a global numbering, an assembled state.
/// let mut k = Matrix::empty();
/// k.add_sub(Handle::new(bloc))?;
/// k.assemble()?;
/// assert_eq!((k.n_rows()?, k.n_cols()?), (2, 2));
/// assert_eq!(k.to_csr()?.nnz(), 2);
/// # Ok::<(), pyrucast::PyrucastError>(())
/// ```
#[derive(Serialize, Deserialize, Default)]
pub struct Matrix {
    subs: Vec<Handle<SubMatrix>>,
    #[serde(skip)]
    assembled: Option<AssembledData>,
    /// Transparently cached factorization (e.g. the solver's sparse LU), reused
    /// across solves on the same matrix. Derived state: never serialized,
    /// type-erased so `containers` stays decoupled from the solver, and cleared
    /// whenever the matrix changes (`add_sub` → `post_push`). Interior mutability
    /// so `solve(&Matrix)` can fill it through a shared reference.
    #[serde(skip)]
    factorization: parking_lot::Mutex<Option<std::sync::Arc<dyn std::any::Any + Send + Sync>>>,
}

crate::impl_aggregate!(Matrix, SubMatrix, sub_matrix, "sub-matrix(es)", {
    /// Refuse a block whose row and column supports stand on two `Coords`, or
    /// on another `Coords` than the first block's: a degree of freedom is a
    /// node id, which only means something inside one `Coords`.
    fn check_push(&self, h: &Handle<SubMatrix>) -> Result<()> {
        let (row, col) = {
            let b = h.read();
            (
                b.row_support().read().coords(),
                b.col_support().read().coords(),
            )
        };
        crate::coords::ensure_same_coords(&row, &col)?;
        let Some(first) = self.subs.first() else {
            return Ok(());
        };
        let a = first.read().coords();
        crate::coords::ensure_same_coords(&a, &row)
    }
    fn post_push(&mut self) {
        self.assembled = None;
        // The matrix content changed ⇒ any cached factorization is stale.
        *self.factorization.get_mut() = None;
    }
    fn display_extra(&self) -> Option<String> {
        let n_rows = self.n_rows().unwrap_or(0);
        let n_cols = self.n_cols().unwrap_or(0);
        let sym = self.symmetric();
        Some(format!(
            ", {} row(s) × {} col(s){}, ~{}",
            n_rows,
            n_cols,
            if sym { ", symmetric" } else { "" },
            human_bytes(self.memory_bytes())
        ))
    }
});

/// One row or column DOF of an aggregate [`Matrix`], in materialised form.
///
/// ```
/// # use pyrucast::aggregate::Aggregate;
/// # use pyrucast::atoms::{ElementType, Node};
/// # use pyrucast::containers::matrix::{DofOrdering, Matrix, SubMatrix, Symmetry};
/// # use pyrucast::containers::mesh::SubMesh;
/// # use pyrucast::coords::Coords;
/// # use pyrucast::handle::Handle;
/// # let coords = Handle::new(Coords::new(1).unwrap());
/// # let a = Node::create_in(coords.clone(), &[0.0]).unwrap();
/// # let b = Node::create_in(coords.clone(), &[1.0]).unwrap();
/// # let support = {
/// #     let mut sm = SubMesh::new(coords.clone(), ElementType::POI1);
/// #     sm.add_cell(&[a.id()]).unwrap();
/// #     sm.add_cell(&[b.id()]).unwrap();
/// #     Handle::new(sm)
/// # };
/// # let bloc = || {
/// #     let mut z = SubMatrix::new(
/// #         support.clone(), support.clone(), vec!["q".into()], vec!["T".into()],
/// #         DofOrdering::NodesThenVars, Symmetry::Full).unwrap();
/// #     z.add_entry(a.id(), "q", a.id(), "T", 2.0).unwrap();
/// #     z.add_entry(a.id(), "q", b.id(), "T", -1.0).unwrap();
/// #     z.add_entry(b.id(), "q", a.id(), "T", -1.0).unwrap();
/// #     z.add_entry(b.id(), "q", b.id(), "T", 2.0).unwrap();
/// #     z
/// # };
/// # use pyrucast::containers::matrix::NamedDof;
/// let mut k = Matrix::empty();
/// k.add_sub(Handle::new(bloc()))?;
/// k.assemble()?;
/// // A row or column DOF of the aggregate, in materialized form.
/// let dofs: Vec<NamedDof> = k.row_dofs()?;
/// assert_eq!(dofs[0], (a.id(), "q".to_string()));
/// # Ok::<(), pyrucast::PyrucastError>(())
/// ```
pub type NamedDof = (NodeId, String);

/// A DOF in **packed** form: the node id in the high 32 bits, the index of its
/// variable in the matrix's name table in the low 32.
///
/// The materialised [`NamedDof`] carries a `String` per DOF: one heap
/// allocation, one hash of a string and one clone for every degree of freedom
/// of the problem, at every assembly, to re-express what a handful of variable
/// names already say. The key says the same thing in eight bytes, and the
/// names live once in the table the key indexes ([`Matrix::dof_vars`]).
///
/// ```
/// # use pyrucast::atoms::NodeId;
/// # use pyrucast::containers::matrix::{dof_key, dof_node, dof_var, DofKey};
/// // Node on top, variable below: two integers in one `u64`.
/// let k: DofKey = dof_key(NodeId(7), 2);
/// assert_eq!(dof_node(k), NodeId(7));
/// assert_eq!(dof_var(k), 2);
/// // Key order is nodes first, then variables — a sort by
/// // key therefore lays the DOFs out node by node.
/// assert!(dof_key(NodeId(7), 2) < dof_key(NodeId(8), 0));
/// ```
pub type DofKey = u64;

/// One side's global DOF numbering, shared rather than copied.
///
/// The row and column orders are handed to several consumers at once — the
/// assembly pattern, the solver, the elimination — and each holds on to its
/// own for as long as it needs it, so they are reference-counted.
///
/// ```
/// # use pyrucast::models::symmetry::MaterialSymmetry;
/// # use pyrucast::aggregate::Aggregate;
/// # use pyrucast::atoms::{ElementType, Node};
/// # use pyrucast::containers::finite_element_space::FiniteElementSpace;
/// # use pyrucast::containers::matrix::DofOrder;
/// # use pyrucast::containers::mesh::{Mesh, SubMesh};
/// # use pyrucast::containers::model::Model;
/// # use pyrucast::coords::Coords;
/// # use pyrucast::handle::Handle;
/// # use pyrucast::ops::{element_field, matrix};
/// # use pyrucast::ops::model;
/// # let coords = Handle::new(Coords::new(1).unwrap());
/// # let a = Node::create_in(coords.clone(), &[0.0]).unwrap();
/// # let b = Node::create_in(coords.clone(), &[1.0]).unwrap();
/// # let mut mesh = Mesh::from_submesh(SubMesh::new(coords, ElementType::SEG2));
/// # mesh.add_cell(&[a.id(), b.id()]).unwrap();
/// # let fes = FiniteElementSpace::lagrange1(&mesh).unwrap();
/// # let model = model::heat_conduction(&fes, MaterialSymmetry::Isotropic).unwrap();
/// # let materials = element_field::material_field(&model, &[("k", 1.0)]).unwrap();
/// # let k = matrix::stiffness(&model, &materials).unwrap();
/// // It numbers the rows: one entry per row of the assembled CSR.
/// let rows: DofOrder = k.row_dof_keys()?;
/// assert_eq!(rows.len(), k.n_rows()?);
/// // And it is **shared**, not rebuilt: two callers asking an assembled matrix
/// // for its numbering get the very same allocation, not a copy of it.
/// assert!(std::sync::Arc::ptr_eq(&rows, &k.row_dof_keys()?));
/// # Ok::<(), pyrucast::PyrucastError>(())
/// ```
pub type DofOrder = std::sync::Arc<Vec<DofKey>>;

/// Pack `(node, var_slot)` into a [`DofKey`].
///
/// ```
/// # use pyrucast::atoms::NodeId;
/// # use pyrucast::containers::matrix::{dof_key, dof_node, dof_var};
/// // Node on top, variable below: both fit in a single `u64`.
/// let k = dof_key(NodeId(7), 2);
/// assert_eq!((dof_node(k), dof_var(k)), (NodeId(7), 2));
/// ```
#[inline]
pub fn dof_key(node: NodeId, var_slot: u32) -> DofKey {
    ((node.0 as u64) << 32) | var_slot as u64
}

/// The node of a [`DofKey`].
///
/// ```
/// # use pyrucast::atoms::NodeId;
/// # use pyrucast::containers::matrix::{dof_key, dof_node};
/// assert_eq!(dof_node(dof_key(NodeId(7), 2)), NodeId(7));
/// ```
#[inline]
pub fn dof_node(key: DofKey) -> NodeId {
    NodeId((key >> 32) as u32)
}

/// The variable slot of a [`DofKey`] — an index into the matrix's name table
/// ([`Matrix::dof_vars`]).
///
/// ```
/// # use pyrucast::atoms::NodeId;
/// # use pyrucast::containers::matrix::{dof_key, dof_var};
/// assert_eq!(dof_var(dof_key(NodeId(7), 2)), 2);
/// ```
#[inline]
pub fn dof_var(key: DofKey) -> u32 {
    (key & 0xffff_ffff) as u32
}

/// A **seen-set** over DOF keys, direct-addressed when the node ids are dense
/// enough to make that cheaper than hashing.
///
/// Node ids index `Coords` directly, so `node × n_vars + var` is a perfect hash
/// whenever the id space is not riddled with holes. When it is — a long-lived
/// `Coords` that has seen many deletions — the flat table would dwarf the DOF
/// set it describes, and a `HashSet` of the (already compact) keys is the
/// honest fallback.
enum DofSeen {
    /// One flag per `(node, var)` slot: `node × n_vars + var`.
    Dense {
        flags: Vec<bool>,
        n_vars: usize,
    },
    Sparse(std::collections::HashSet<DofKey>),
}

impl DofSeen {
    /// Sized for `n_vars` variables over node ids up to `max_node`, holding
    /// `n_dofs` DOFs. Goes dense unless the flat table would cost more than
    /// eight flags per DOF actually stored.
    fn new(max_node: u32, n_vars: usize, n_dofs: usize) -> Self {
        let slots = (max_node as usize + 1).saturating_mul(n_vars.max(1));
        if slots <= n_dofs.saturating_mul(8).max(1024) {
            DofSeen::Dense {
                flags: vec![false; slots],
                n_vars: n_vars.max(1),
            }
        } else {
            DofSeen::Sparse(std::collections::HashSet::with_capacity(n_dofs))
        }
    }

    /// Record `key`; `true` the first time it is seen.
    #[inline]
    fn insert(&mut self, key: DofKey) -> bool {
        match self {
            DofSeen::Dense { flags, n_vars } => {
                let i = dof_node(key).0 as usize * *n_vars + dof_var(key) as usize;
                let fresh = !flags[i];
                flags[i] = true;
                fresh
            }
            DofSeen::Sparse(set) => set.insert(key),
        }
    }
}

/// Spell a packed key for an error message — `"node 9 · imposed"`.
fn dof_text(key: DofKey, vars: &[String]) -> String {
    format!("node {} · {}", dof_node(key).0, vars[dof_var(key) as usize])
}

/// Record one conjugate pair in the two global orders.
///
/// The two sides advance **together** or not at all. A DOF that is new on one
/// side and already placed on the other means the same dual DOF has been
/// declared conjugate to two different primal ones: a contradiction between
/// blocks, reported rather than papered over — the reader counts, it does not
/// correct.
fn push_conjugate(
    seen_row: &mut DofSeen,
    seen_col: &mut DofSeen,
    out_row: &mut Vec<DofKey>,
    out_col: &mut Vec<DofKey>,
    vars: &[String],
    r: DofKey,
    c: DofKey,
) -> Result<()> {
    let fresh_row = seen_row.insert(r);
    let fresh_col = seen_col.insert(c);
    if fresh_row != fresh_col {
        return Err(PyrucastError::Message(format!(
            "Matrix: {} and {} are declared conjugate, but one of them is already \
             paired with another DOF — two blocks disagree on what faces what",
            dof_text(r, vars),
            dof_text(c, vars)
        )));
    }
    if fresh_row {
        out_row.push(r);
        out_col.push(c);
    }
    Ok(())
}

/// Both sides of a conjugate run must hold the same number of DOFs.
fn conjugate_lengths(rows: usize, cols: usize, what: &str) -> Result<()> {
    if rows != cols {
        return Err(PyrucastError::Message(format!(
            "Matrix: {what} faces {rows} row DOF(s) with {cols} column DOF(s); a block \
             declaring symmetry must be square, and the two members of a pair must be \
             each other's transpose"
        )));
    }
    Ok(())
}

/// Global CSR sparsity pattern plus the DOF numbering it indexes.
///
/// A pure function of a model's **block structure** — not of the material
/// values — so it can be built once and reused across assemblies of the same
/// model (materials change, sparsity does not). The assembler
/// ([`crate::ops::matrix`]) builds it from a [`Matrix`]'s blocks and caches it
/// on the model (see `Model::matrix_pattern`); the numeric scatter then only
/// fills the values at each entry's fixed slot.
///
/// ```
/// # use pyrucast::aggregate::Aggregate;
/// # use pyrucast::atoms::{ElementType, Node};
/// # use pyrucast::containers::matrix::{DofOrdering, Matrix, SubMatrix, Symmetry};
/// # use pyrucast::containers::mesh::SubMesh;
/// # use pyrucast::coords::Coords;
/// # use pyrucast::handle::Handle;
/// # let coords = Handle::new(Coords::new(1).unwrap());
/// # let a = Node::create_in(coords.clone(), &[0.0]).unwrap();
/// # let b = Node::create_in(coords.clone(), &[1.0]).unwrap();
/// # let support = {
/// #     let mut sm = SubMesh::new(coords.clone(), ElementType::POI1);
/// #     sm.add_cell(&[a.id()]).unwrap();
/// #     sm.add_cell(&[b.id()]).unwrap();
/// #     Handle::new(sm)
/// # };
/// # let bloc = || {
/// #     let mut z = SubMatrix::new(
/// #         support.clone(), support.clone(), vec!["q".into()], vec!["T".into()],
/// #         DofOrdering::NodesThenVars, Symmetry::Full).unwrap();
/// #     z.add_entry(a.id(), "q", a.id(), "T", 2.0).unwrap();
/// #     z.add_entry(a.id(), "q", b.id(), "T", -1.0).unwrap();
/// #     z.add_entry(b.id(), "q", a.id(), "T", -1.0).unwrap();
/// #     z.add_entry(b.id(), "q", b.id(), "T", 2.0).unwrap();
/// #     z
/// # };
/// # use pyrucast::ops::scatter;
/// let mut k = Matrix::empty();
/// k.add_sub(Handle::new(bloc()))?;
/// k.assemble()?;
/// // A pure function of the model's **structure**, not of its materials:
/// // built once, reused from one assembly to the next.
/// let motif = scatter::build_pattern(&k)?;
/// assert_eq!(motif.nnz(), 4);
/// assert_eq!(motif.row_offsets.len(), motif.row_keys.len() + 1);
/// # Ok::<(), pyrucast::PyrucastError>(())
/// ```
#[derive(Clone)]
pub struct AssemblyPattern {
    /// The variable name table the DOF keys index — interned once for the whole
    /// pattern, rows and columns together.
    pub vars: std::sync::Arc<Vec<String>>,
    /// Global row DOFs as packed [`DofKey`]s, in CSR row order. Held by `Arc`
    /// for the same reason as the sparsity below: every matrix assembled from
    /// this pattern **shares** the numbering instead of copying it.
    pub row_keys: std::sync::Arc<Vec<DofKey>>,
    /// Global column DOFs as packed [`DofKey`]s, in CSR column order. Shared
    /// like [`row_keys`](Self::row_keys).
    pub col_keys: std::sync::Arc<Vec<DofKey>>,
    /// CSR row offsets, length `row_keys.len() + 1`. Held by `Arc` because the
    /// assembled matrices built from this pattern **share** it rather than each
    /// copying the sparsity out.
    pub row_offsets: std::sync::Arc<Vec<usize>>,
    /// CSR column indices, sorted within each row, length `row_offsets[nrows]`.
    /// Shared like [`row_offsets`](Self::row_offsets).
    pub col_indices: std::sync::Arc<Vec<usize>>,
    /// Precomputed value-array slot of every entry each block contributes, one
    /// entry per block in the matrix's `subs` order. Since the pattern is
    /// material-independent and cached, the `binary_search` that maps a
    /// block-local `(r, c)` to its CSR slot is paid **once here**, not on every
    /// assembly's numeric scatter. The scatter reads these back directly (see
    /// [`crate::ops::scatter`]).
    pub block_slots: Vec<BlockSlots>,
}

/// Precomputed CSR value-array slots for one block, aligned with the order in
/// which the scatter reads its values. A computed block's slots are grouped per
/// cell ([`CellSlots`]), in the `(li, di, lj, pj)` order of
/// `element_block_pattern` in which its kernels write `ke`. A literal block's
/// slots follow its `local_coo_arrays` order.
///
/// ```
/// # use pyrucast::aggregate::Aggregate;
/// # use pyrucast::atoms::{ElementType, Node};
/// # use pyrucast::containers::matrix::{DofOrdering, Matrix, SubMatrix, Symmetry};
/// # use pyrucast::containers::mesh::SubMesh;
/// # use pyrucast::coords::Coords;
/// # use pyrucast::handle::Handle;
/// # let coords = Handle::new(Coords::new(1).unwrap());
/// # let a = Node::create_in(coords.clone(), &[0.0]).unwrap();
/// # let b = Node::create_in(coords.clone(), &[1.0]).unwrap();
/// # let support = {
/// #     let mut sm = SubMesh::new(coords.clone(), ElementType::POI1);
/// #     sm.add_cell(&[a.id()]).unwrap();
/// #     sm.add_cell(&[b.id()]).unwrap();
/// #     Handle::new(sm)
/// # };
/// # let bloc = || {
/// #     let mut z = SubMatrix::new(
/// #         support.clone(), support.clone(), vec!["q".into()], vec!["T".into()],
/// #         DofOrdering::NodesThenVars, Symmetry::Full).unwrap();
/// #     z.add_entry(a.id(), "q", a.id(), "T", 2.0).unwrap();
/// #     z.add_entry(a.id(), "q", b.id(), "T", -1.0).unwrap();
/// #     z.add_entry(b.id(), "q", a.id(), "T", -1.0).unwrap();
/// #     z.add_entry(b.id(), "q", b.id(), "T", 2.0).unwrap();
/// #     z
/// # };
/// # use pyrucast::containers::matrix::BlockSlots;
/// # use pyrucast::ops::scatter;
/// let mut k = Matrix::empty();
/// k.add_sub(Handle::new(bloc()))?;
/// k.assemble()?;
/// // A **literal** block lays its slots out in its COO order;
/// // a computed block groups them per cell, in the order the kernel
/// // writes them.
/// let motif = scatter::build_pattern(&k)?;
/// match &motif.block_slots[0] {
///     BlockSlots::Literal(slots) => assert_eq!(slots.len(), 4),
///     _ => unreachable!("this block carries its values"),
/// }
/// # Ok::<(), pyrucast::PyrucastError>(())
/// ```
#[derive(Clone)]
pub enum BlockSlots {
    /// A computed block: its slots, cell by cell.
    Computed(CellSlots),
    /// One slot per COO entry (literal block).
    Literal(Vec<usize>),
}

/// The CSR slots of a computed block, cell by cell: `stride` bases per cell, in
/// the kernel's `(li, di, lj, pj)` order taken `run` entries at a time. Base `b`
/// stands for the `run` consecutive slots `b, b + 1, …`.
///
/// `run` is `n_primal` when the pattern checked that a node's primal columns
/// are consecutive: [`DofOrdering::NodesThenVars`] numbers them so, and a CSR
/// row keeps its columns sorted, so they land in consecutive slots. One base
/// then stands for `n_primal` slots, which divides the block's index memory by
/// as much — three, for a 3-D elasticity. Otherwise `run` is 1, and each entry
/// has its own base.
///
/// One buffer holds the bases of every cell: a `Vec` per cell would mean ten
/// million allocations on a solid mesh, and `u32` is half the width of `usize`.
///
/// ```
/// # use pyrucast::models::symmetry::MaterialSymmetry;
/// # use pyrucast::atoms::{ElementType, Node};
/// # use pyrucast::containers::finite_element_space::FiniteElementSpace;
/// # use pyrucast::containers::mesh::{Mesh, SubMesh};
/// # use pyrucast::coords::Coords;
/// # use pyrucast::handle::Handle;
/// # use pyrucast::ops::{element_field, matrix, model, scatter};
/// # let coords = Handle::new(Coords::new(2).unwrap());
/// # let n: Vec<Node> = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]
/// #     .iter().map(|p| Node::create_in(coords.clone(), p).unwrap()).collect();
/// # let mut sm = SubMesh::new(coords.clone(), ElementType::TRI3);
/// # sm.add_cell(&[n[0].id(), n[1].id(), n[2].id()]).unwrap();
/// # let fes = FiniteElementSpace::lagrange1(&Mesh::from_submesh(sm)).unwrap();
/// # let model = model::heat_conduction(&fes, MaterialSymmetry::Isotropic).unwrap();
/// # let materials = element_field::material_field(&model, &[("k", 1.0)]).unwrap();
/// use pyrucast::containers::matrix::BlockSlots;
/// let k = matrix::stiffness(&model, &materials)?;
/// let pattern = scatter::build_pattern(&k)?;
/// // The conduction's block is computed by its kernel: its slots, cell by cell.
/// assert!(matches!(pattern.block_slots[0], BlockSlots::Computed(_)));
/// # Ok::<(), pyrucast::PyrucastError>(())
/// ```
#[derive(Clone)]
pub struct CellSlots {
    pub(crate) bases: Vec<u32>,
    pub(crate) stride: usize,
    pub(crate) run: usize,
}

impl CellSlots {
    /// The number of values in the `ke` of one cell.
    pub(crate) fn entries_per_cell(&self) -> usize {
        self.stride * self.run
    }

    /// Add `factor · ke`, the element matrix of `cell`, into `values` at its
    /// slots.
    ///
    /// The caller makes sure that no other thread writes these slots at the
    /// same time: the cells of one colour share no node.
    #[inline]
    pub(crate) fn add(&self, cell: usize, ke: &[f64], values: &[AtomicU64], factor: f64) {
        let bases = &self.bases[cell * self.stride..(cell + 1) * self.stride];
        for (&base, entries) in bases.iter().zip(ke.chunks_exact(self.run)) {
            for (p, &v) in entries.iter().enumerate() {
                add_atomic(&values[base as usize + p], v * factor);
            }
        }
    }
}

impl AssemblyPattern {
    /// Value-array slot of global entry `(r, c)`. `c` must be present in row
    /// `r`'s column set — it is, for any entry a block contributes (the pattern
    /// was built from exactly those entries).
    ///
    /// Only the pattern build calls this; the numeric scatter reads the
    /// precomputed [`AssemblyPattern::block_slots`] instead.
    #[inline]
    pub(crate) fn slot(&self, r: usize, c: usize) -> usize {
        let base = self.row_offsets[r];
        let seg = &self.col_indices[base..self.row_offsets[r + 1]];
        base + seg
            .binary_search(&c)
            .expect("scatter: entry (r, c) absent from the CSR pattern")
    }

    /// Number of stored entries (CSR `nnz`).
    ///
    /// ```
    /// # use pyrucast::aggregate::Aggregate;
    /// # use pyrucast::atoms::{ElementType, Node};
    /// # use pyrucast::containers::matrix::{DofOrdering, Matrix, SubMatrix, Symmetry};
    /// # use pyrucast::containers::mesh::SubMesh;
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # let coords = Handle::new(Coords::new(1).unwrap());
    /// # let a = Node::create_in(coords.clone(), &[0.0]).unwrap();
    /// # let b = Node::create_in(coords.clone(), &[1.0]).unwrap();
    /// # let support = {
    /// #     let mut sm = SubMesh::new(coords.clone(), ElementType::POI1);
    /// #     sm.add_cell(&[a.id()]).unwrap();
    /// #     sm.add_cell(&[b.id()]).unwrap();
    /// #     Handle::new(sm)
    /// # };
    /// # let bloc = || {
    /// #     let mut z = SubMatrix::new(
    /// #         support.clone(), support.clone(), vec!["q".into()], vec!["T".into()],
    /// #         DofOrdering::NodesThenVars, Symmetry::Full).unwrap();
    /// #     z.add_entry(a.id(), "q", a.id(), "T", 2.0).unwrap();
    /// #     z.add_entry(a.id(), "q", b.id(), "T", -1.0).unwrap();
    /// #     z.add_entry(b.id(), "q", a.id(), "T", -1.0).unwrap();
    /// #     z.add_entry(b.id(), "q", b.id(), "T", 2.0).unwrap();
    /// #     z
    /// # };
    /// # use pyrucast::ops::scatter;
    /// let mut k = Matrix::empty();
    /// k.add_sub(Handle::new(bloc()))?;
    /// k.assemble()?;
    /// let motif = scatter::build_pattern(&k)?;
    /// // The number of **stored** entries — the CSR's, not the blocks'.
    /// assert_eq!(motif.nnz(), motif.col_indices.len());
    /// # Ok::<(), pyrucast::PyrucastError>(())
    /// ```
    pub fn nnz(&self) -> usize {
        self.col_indices.len()
    }

    /// The row DOFs in materialised `(node, variable name)` form.
    ///
    /// The pattern numbers with packed keys; this is the translation for the
    /// callers that speak names, and it allocates a `String` per DOF — so it
    /// belongs at an API edge, never inside an assembly.
    ///
    /// ```
    /// # use pyrucast::models::symmetry::MaterialSymmetry;
    /// # use pyrucast::aggregate::Aggregate;
    /// # use pyrucast::atoms::{ElementType, Node};
    /// # use pyrucast::containers::finite_element_space::FiniteElementSpace;
    /// # use pyrucast::containers::mesh::{Mesh, SubMesh};
    /// # use pyrucast::containers::model::Model;
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # use pyrucast::ops::{element_field, matrix, scatter};
    /// # use pyrucast::ops::model;
    /// # let coords = Handle::new(Coords::new(1).unwrap());
    /// # let a = Node::create_in(coords.clone(), &[0.0]).unwrap();
    /// # let b = Node::create_in(coords.clone(), &[1.0]).unwrap();
    /// # let mut mesh = Mesh::from_submesh(SubMesh::new(coords, ElementType::SEG2));
    /// # mesh.add_cell(&[a.id(), b.id()]).unwrap();
    /// # let fes = FiniteElementSpace::lagrange1(&mesh).unwrap();
    /// # let model = model::heat_conduction(&fes, MaterialSymmetry::Isotropic).unwrap();
    /// # let materials = element_field::material_field(&model, &[("k", 1.0)]).unwrap();
    /// # let k = matrix::stiffness(&model, &materials).unwrap();
    /// # let motif = scatter::build_pattern(&k)?;
    /// // The pattern numbers in keys; names, it gives back on demand.
    /// assert_eq!(motif.row_dofs()[0], (a.id(), "q".to_string()));
    /// assert_eq!(motif.row_dofs().len(), motif.row_keys.len());
    /// # Ok::<(), pyrucast::PyrucastError>(())
    /// ```
    pub fn row_dofs(&self) -> Vec<NamedDof> {
        self.named(&self.row_keys)
    }

    /// The column DOFs in materialised form — see
    /// [`row_dofs`](Self::row_dofs).
    ///
    /// ```
    /// # use pyrucast::models::symmetry::MaterialSymmetry;
    /// # use pyrucast::aggregate::Aggregate;
    /// # use pyrucast::atoms::{ElementType, Node};
    /// # use pyrucast::containers::finite_element_space::FiniteElementSpace;
    /// # use pyrucast::containers::mesh::{Mesh, SubMesh};
    /// # use pyrucast::containers::model::Model;
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # use pyrucast::ops::{element_field, matrix, scatter};
    /// # use pyrucast::ops::model;
    /// # let coords = Handle::new(Coords::new(1).unwrap());
    /// # let a = Node::create_in(coords.clone(), &[0.0]).unwrap();
    /// # let b = Node::create_in(coords.clone(), &[1.0]).unwrap();
    /// # let mut mesh = Mesh::from_submesh(SubMesh::new(coords, ElementType::SEG2));
    /// # mesh.add_cell(&[a.id(), b.id()]).unwrap();
    /// # let fes = FiniteElementSpace::lagrange1(&mesh).unwrap();
    /// # let model = model::heat_conduction(&fes, MaterialSymmetry::Isotropic).unwrap();
    /// # let materials = element_field::material_field(&model, &[("k", 1.0)]).unwrap();
    /// # let k = matrix::stiffness(&model, &materials).unwrap();
    /// # let motif = scatter::build_pattern(&k)?;
    /// // On the columns, the primal variable.
    /// assert_eq!(motif.col_dofs()[0], (a.id(), "T".to_string()));
    /// # Ok::<(), pyrucast::PyrucastError>(())
    /// ```
    pub fn col_dofs(&self) -> Vec<NamedDof> {
        self.named(&self.col_keys)
    }

    /// Wrap `values` — the numeric phase's output, in this pattern's slot order
    /// — into an assembled CSR that **shares** this pattern's sparsity.
    pub(crate) fn assembled_csr(&self, values: Vec<f64>) -> AssembledCsr {
        AssembledCsr {
            row_offsets: self.row_offsets.clone(),
            col_indices: self.col_indices.clone(),
            values,
            ncols: self.col_keys.len(),
        }
    }

    fn named(&self, keys: &[DofKey]) -> Vec<NamedDof> {
        keys.iter()
            .map(|&k| (dof_node(k), self.vars[dof_var(k) as usize].clone()))
            .collect()
    }
}

/// Sort each row segment `pairs[bounds[i]..bounds[i+1]]` by column, in place and
/// in parallel. `bounds` are absolute offsets into the original buffer (so
/// `bounds[0]` is this slice's base); recursion splits the **row range** and the
/// buffer together via `split_at_mut`, giving each task a disjoint slice. The
/// sort is stable, preserving the stream order of equal columns.
fn sort_rows_in_place(pairs: &mut [(usize, f64)], bounds: &[usize]) {
    let nrows = bounds.len() - 1;
    let base = bounds[0];
    // Below this many entries, the task-spawn overhead outweighs the work: sort
    // the remaining rows serially.
    const SERIAL_BELOW: usize = 4096;
    if nrows <= 1 || pairs.len() < SERIAL_BELOW {
        for i in 0..nrows {
            pairs[bounds[i] - base..bounds[i + 1] - base].sort_by_key(|&(c, _)| c);
        }
        return;
    }
    let mid = nrows / 2;
    let (left, right) = pairs.split_at_mut(bounds[mid] - base);
    rayon::join(
        || sort_rows_in_place(left, &bounds[..=mid]),
        || sort_rows_in_place(right, &bounds[mid..]),
    );
}

/// Build a CSR matrix from unsorted global `(row, col, value)` triplets,
/// **summing duplicates**, in parallel. Equivalent to
/// `CsrMatrix::from(&CooMatrix::try_from_triplets(…))`.
///
/// Uses a counting sort by row (cache-friendly bucket scatter) so the only
/// comparison sort is *within* each row — tiny segments sorted across rows in
/// parallel ([`sort_rows_in_place`]). The histogram, scatter and final
/// dedup-and-sum scan are O(nnz) serial passes. The per-row sort is stable, so
/// equal `(row, col)` entries are summed in stream order — bit-for-bit identical
/// to the serial path.
#[allow(clippy::type_complexity)]
fn csr_from_triplets_parallel(
    nrows: usize,
    _ncols: usize,
    triplets: Vec<(usize, usize, f64)>,
) -> (Vec<usize>, Vec<usize>, Vec<f64>) {
    let nnz = triplets.len();
    // 1. Entries per row → exclusive prefix sum → per-row bucket bounds.
    let mut bounds = vec![0usize; nrows + 1];
    for &(r, _, _) in &triplets {
        bounds[r + 1] += 1;
    }
    for r in 0..nrows {
        bounds[r + 1] += bounds[r];
    }
    // 2. Scatter (col, val) into each row's bucket, preserving stream order.
    let mut cursor: Vec<usize> = bounds[..nrows].to_vec();
    let mut pairs = vec![(0usize, 0.0f64); nnz];
    for (r, c, v) in triplets {
        pairs[cursor[r]] = (c, v);
        cursor[r] += 1;
    }
    // 3. Sort each row's columns, in place and across rows in parallel.
    sort_rows_in_place(&mut pairs, &bounds);
    // 4. Serial scan: emit one CSR entry per distinct (row, col), summing dups.
    let mut row_offsets = vec![0usize; nrows + 1];
    let mut col_indices: Vec<usize> = Vec::with_capacity(nnz);
    let mut values: Vec<f64> = Vec::with_capacity(nnz);
    for r in 0..nrows {
        let mut last_col: Option<usize> = None;
        for &(c, v) in &pairs[bounds[r]..bounds[r + 1]] {
            if last_col == Some(c) {
                *values.last_mut().unwrap() += v;
            } else {
                col_indices.push(c);
                values.push(v);
                row_offsets[r + 1] += 1;
                last_col = Some(c);
            }
        }
    }
    for r in 0..nrows {
        row_offsets[r + 1] += row_offsets[r];
    }
    (row_offsets, col_indices, values)
}

impl Matrix {
    /// Assemble a matrix of **written** blocks only, without leaving this
    /// container: the DOF orders, then the values summed into a CSR. A sum
    /// with an unassembled operand needs it ([`literal_values`](Self::literal_values)),
    /// and so do the tests that check the assemblers against it. The public
    /// entry point is [`assemble`](Self::assemble), which also computes the
    /// computed blocks. Does nothing on an assembled matrix.
    ///
    /// **Errors**: a computed block, whose values only the model's kernel
    /// computes — and `containers` does not depend on `models`.
    pub(crate) fn assemble_written(&mut self) -> Result<()> {
        if self.assembled.is_some() {
            return Ok(());
        }
        if self.iter().any(|h| h.read().is_computed()) {
            return Err(PyrucastError::Message(
                "Matrix::assemble_written: this matrix carries a computed block, \
                 whose values only Matrix::assemble computes"
                    .into(),
            ));
        }
        let vars = std::sync::Arc::new(self.field_names());
        let (row_keys, col_keys) = self.dof_orders(&vars)?;
        let triplets = self.build_global_triplets(&vars, &row_keys, &col_keys);
        let (row_offsets, col_indices, values) =
            csr_from_triplets_parallel(row_keys.len(), col_keys.len(), triplets);
        let csr = AssembledCsr {
            row_offsets: std::sync::Arc::new(row_offsets),
            col_indices: std::sync::Arc::new(col_indices),
            values,
            ncols: col_keys.len(),
        };
        self.set_values(AssembledData {
            vars,
            row_keys: std::sync::Arc::new(row_keys),
            col_keys: std::sync::Arc::new(col_keys),
            csr,
        });
        Ok(())
    }

    /// Hand over the values an assembler of [`crate::ops::matrix`] computed.
    /// `row_keys` / `col_keys` are this matrix's DOF orders (those of
    /// [`row_dofs`](Self::row_dofs) / [`col_dofs`](Self::col_dofs)) and index
    /// `csr`. The values of a computed block are computed there, by the
    /// model's kernel, which `containers` does not depend on.
    pub(crate) fn set_assembled(
        &mut self,
        vars: std::sync::Arc<Vec<String>>,
        row_keys: std::sync::Arc<Vec<DofKey>>,
        col_keys: std::sync::Arc<Vec<DofKey>>,
        csr: AssembledCsr,
    ) {
        self.set_values(AssembledData {
            vars,
            row_keys,
            col_keys,
            csr,
        });
    }

    /// Give the matrix its values, and seal every block they were computed
    /// from: a block's later [`add_entry`](SubMatrix::add_entry) would change
    /// what the values say without changing them. Every path to an assembled
    /// matrix goes through here, except scaling, whose blocks are copies of
    /// blocks already sealed.
    fn set_values(&mut self, values: AssembledData) {
        for h in &*self {
            seal(h);
        }
        self.assembled = Some(values);
    }

    /// Whether the values are there: assembled by an assembler or by
    /// [`assemble`](Self::assemble), or added by a sum.
    pub(crate) fn is_assembled(&self) -> bool {
        self.assembled.is_some()
    }

    fn assembled_or_err(&self) -> Result<&AssembledData> {
        self.assembled.as_ref().ok_or_else(|| {
            PyrucastError::Message("Matrix has no assembled values; call assemble() first".into())
        })
    }

    /// The cached factorization downcast to `T`, if one is present and of that
    /// type. Lets the solver reuse a previous factorization transparently.
    ///
    /// ```
    /// # use pyrucast::aggregate::Aggregate;
    /// # use pyrucast::atoms::{ElementType, Node};
    /// # use pyrucast::containers::matrix::{DofOrdering, Matrix, SubMatrix, Symmetry};
    /// # use pyrucast::containers::mesh::SubMesh;
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # let coords = Handle::new(Coords::new(1).unwrap());
    /// # let a = Node::create_in(coords.clone(), &[0.0]).unwrap();
    /// # let b = Node::create_in(coords.clone(), &[1.0]).unwrap();
    /// # let support = {
    /// #     let mut sm = SubMesh::new(coords.clone(), ElementType::POI1);
    /// #     sm.add_cell(&[a.id()]).unwrap();
    /// #     sm.add_cell(&[b.id()]).unwrap();
    /// #     Handle::new(sm)
    /// # };
    /// # let bloc = || {
    /// #     let mut z = SubMatrix::new(
    /// #         support.clone(), support.clone(), vec!["q".into()], vec!["T".into()],
    /// #         DofOrdering::NodesThenVars, Symmetry::Full).unwrap();
    /// #     z.add_entry(a.id(), "q", a.id(), "T", 2.0).unwrap();
    /// #     z.add_entry(a.id(), "q", b.id(), "T", -1.0).unwrap();
    /// #     z.add_entry(b.id(), "q", a.id(), "T", -1.0).unwrap();
    /// #     z.add_entry(b.id(), "q", b.id(), "T", 2.0).unwrap();
    /// #     z
    /// # };
    /// # use std::sync::Arc;
    /// let mut k = Matrix::empty();
    /// k.add_sub(Handle::new(bloc()))?;
    /// k.assemble()?;
    /// assert!(k.cached_factorization::<usize>().is_none()); // nothing yet
    /// k.store_factorization(Arc::new(42usize));
    /// // The downcast is checked: another type yields nothing.
    /// assert!(k.cached_factorization::<String>().is_none());
    /// assert_eq!(k.cached_factorization::<usize>().as_deref(), Some(&42));
    /// # Ok::<(), pyrucast::PyrucastError>(())
    /// ```
    pub fn cached_factorization<T: std::any::Any + Send + Sync>(
        &self,
    ) -> Option<std::sync::Arc<T>> {
        let arc = self.factorization.lock().as_ref().cloned()?;
        arc.downcast::<T>().ok()
    }

    /// Store a freshly computed factorization for transparent reuse. Cleared
    /// automatically whenever the matrix changes (`add_sub`).
    ///
    /// ```
    /// # use pyrucast::aggregate::Aggregate;
    /// # use pyrucast::atoms::{ElementType, Node};
    /// # use pyrucast::containers::matrix::{DofOrdering, Matrix, SubMatrix, Symmetry};
    /// # use pyrucast::containers::mesh::SubMesh;
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # let coords = Handle::new(Coords::new(1).unwrap());
    /// # let a = Node::create_in(coords.clone(), &[0.0]).unwrap();
    /// # let b = Node::create_in(coords.clone(), &[1.0]).unwrap();
    /// # let support = {
    /// #     let mut sm = SubMesh::new(coords.clone(), ElementType::POI1);
    /// #     sm.add_cell(&[a.id()]).unwrap();
    /// #     sm.add_cell(&[b.id()]).unwrap();
    /// #     Handle::new(sm)
    /// # };
    /// # let bloc = || {
    /// #     let mut z = SubMatrix::new(
    /// #         support.clone(), support.clone(), vec!["q".into()], vec!["T".into()],
    /// #         DofOrdering::NodesThenVars, Symmetry::Full).unwrap();
    /// #     z.add_entry(a.id(), "q", a.id(), "T", 2.0).unwrap();
    /// #     z.add_entry(a.id(), "q", b.id(), "T", -1.0).unwrap();
    /// #     z.add_entry(b.id(), "q", a.id(), "T", -1.0).unwrap();
    /// #     z.add_entry(b.id(), "q", b.id(), "T", 2.0).unwrap();
    /// #     z
    /// # };
    /// # use std::sync::Arc;
    /// let mut k = Matrix::empty();
    /// k.add_sub(Handle::new(bloc()))?;
    /// k.assemble()?;
    /// // The solver drops its factorization here to reuse it as is at the next
    /// // step; any change to the matrix wipes it.
    /// k.store_factorization(Arc::new(42usize));
    /// assert_eq!(k.cached_factorization::<usize>().as_deref(), Some(&42));
    /// # Ok::<(), pyrucast::PyrucastError>(())
    /// ```
    pub fn store_factorization(
        &self,
        factorization: std::sync::Arc<dyn std::any::Any + Send + Sync>,
    ) {
        *self.factorization.lock() = Some(factorization);
    }

    // ── Block-traversal helpers (no assembly required) ──────────────────

    /// Deduplicated concatenation of the blocks' row (or col) DOFs, as packed
    /// [`DofKey`]s — the global DOF numbering.
    ///
    /// O(total block DOFs), and **allocation-free per DOF**: the variable names
    /// are resolved to slots once per block, the dedup runs on a direct-addressed
    /// seen-set over the packed keys ([`DofSeen`]), and nothing here builds a
    /// `String`.
    ///
    /// Order: **solver order** when the backing `Coords` carries a
    /// [`permutation`](crate::coords::Coords::permutation) (stable
    /// sort by the node's permutation index, so the per-node variable order is
    /// preserved); otherwise **first-seen**: the blocks alone decide it.
    fn collect_dof_keys(&self, row: bool, vars: &[String]) -> Vec<DofKey> {
        let slot_of: HashMap<String, u32> = vars
            .iter()
            .cloned()
            .enumerate()
            .map(|(i, v)| (v, i as u32))
            .collect();

        // Size the seen-set before filling it: the DOF total bounds the output,
        // the largest node id bounds the direct-addressed table.
        let (mut total, mut max_node) = (0usize, 0u32);
        for h in self {
            let sub = h.read();
            let support = if row {
                sub.row_support().read()
            } else {
                sub.col_support().read()
            };
            total += if row { sub.n_rows() } else { sub.n_cols() };
            for n in support.connectivity() {
                max_node = max_node.max(n.0);
            }
        }

        let mut seen = DofSeen::new(max_node, vars.len(), total);
        let mut out: Vec<DofKey> = Vec::with_capacity(total);
        for h in self {
            let sub = h.read();
            let keys = if row {
                sub.row_dof_keys_with(&sub.row_support().read(), &slot_of)
            } else {
                sub.col_dof_keys_with(&sub.col_support().read(), &slot_of)
            };
            for k in keys {
                if seen.insert(k) {
                    out.push(k);
                }
            }
        }

        if let Some(first) = self.iter().next() {
            let coords_h = first.read().coords();
            if let Some(perm) = coords_h.read().permutation() {
                // Stable, so a node's variables keep their relative order.
                out.par_sort_by_key(|&k| perm[dof_node(k).0 as usize]);
            }
        }
        out
    }

    /// The two global DOF orders, row and column.
    ///
    /// They are built **together** wherever the blocks tell which DOFs face each
    /// other, so that rank `i` holds conjugate DOFs on both sides — which is what
    /// makes the array of a [symmetric](Self::symmetric) matrix symmetric and not
    /// merely the operator it represents, and what puts the non-zeros of a
    /// non-symmetric tangent at symmetric places. A matrix that is not symmetric
    /// may hold blocks that pair nothing, or disagree (a rectangular one, half of
    /// a pair): its two orders are then collected independently.
    fn dof_orders(&self, vars: &[String]) -> Result<(Vec<DofKey>, Vec<DofKey>)> {
        match self.collect_conjugate_dof_keys(vars) {
            Err(_) if !self.symmetric() => Ok((
                self.collect_dof_keys(true, vars),
                self.collect_dof_keys(false, vars),
            )),
            orders => orders,
        }
    }

    /// Both DOF orders in **one** walk, conjugate rank for rank.
    ///
    /// Nothing here learns that `q` is the dual of `T`. It reads only which
    /// *positions* correspond, which the blocks already declare:
    ///
    /// - a `Full` block is square over one support (a physics block hands the
    ///   **same handle** to both sides) with its dual and primal variables
    ///   matched by position, so its row `k` faces its own column `k`; a `None`
    ///   block over one support too, whatever its values;
    /// - a `Half` pair crosses: [`pairs_are_mutual_transposes`] already holds
    ///   that one block's row support **is** the other's column support, by
    ///   handle identity. So `a`'s rows face `b`'s columns, and `a`'s columns
    ///   face `b`'s rows.
    ///
    /// [`pairs_are_mutual_transposes`]: Self::pairs_are_mutual_transposes
    fn collect_conjugate_dof_keys(&self, vars: &[String]) -> Result<(Vec<DofKey>, Vec<DofKey>)> {
        let slot_of: HashMap<String, u32> = vars
            .iter()
            .cloned()
            .enumerate()
            .map(|(i, v)| (v, i as u32))
            .collect();

        // Both sides bound the seen-sets here, the walk filling them in step.
        let (mut total, mut max_node) = (0usize, 0u32);
        for h in self {
            let sub = h.read();
            total += sub.n_rows();
            for support in [sub.row_support(), sub.col_support()] {
                for n in support.read().connectivity() {
                    max_node = max_node.max(n.0);
                }
            }
        }

        let mut seen_row = DofSeen::new(max_node, vars.len(), total);
        let mut seen_col = DofSeen::new(max_node, vars.len(), total);
        let mut out_row: Vec<DofKey> = Vec::with_capacity(total);
        let mut out_col: Vec<DofKey> = Vec::with_capacity(total);
        let mut consumed = vec![false; self.len()];

        for (i, h) in self.iter().enumerate() {
            if consumed[i] {
                continue;
            }
            let a = h.read();
            // Each support guard is taken and dropped on its own: the two sides
            // of a pair share one `SubMesh`, and holding both at once would mean
            // two read locks on the same lock.
            let a_rows = {
                let g = a.row_support().read();
                a.row_dof_keys_with(&g, &slot_of)
            };
            let a_cols = {
                let g = a.col_support().read();
                a.col_dof_keys_with(&g, &slot_of)
            };
            match a.symmetry() {
                Symmetry::None if !Handle::same_object(a.row_support(), a.col_support()) => {
                    return Err(PyrucastError::Message(
                        "Matrix: a block between two supports pairs none of its DOFs".into(),
                    ));
                }
                Symmetry::Full | Symmetry::None => {
                    conjugate_lengths(a_rows.len(), a_cols.len(), "a block over one support")?;
                    for (&r, &c) in a_rows.iter().zip(a_cols.iter()) {
                        push_conjugate(
                            &mut seen_row,
                            &mut seen_col,
                            &mut out_row,
                            &mut out_col,
                            vars,
                            r,
                            c,
                        )?;
                    }
                }
                Symmetry::Half(id) => {
                    // The other member: same group, **other** low bit. Two blocks
                    // sharing the bit are the same member and do not cross.
                    let partner = self.iter().enumerate().position(|(j, g)| {
                        j != i
                            && !consumed[j]
                            && matches!(g.read().symmetry(),
                                Symmetry::Half(o) if o & !1 == id & !1 && o & 1 != id & 1)
                    });
                    let Some(j) = partner else {
                        return Err(PyrucastError::Message(
                            "Matrix: a Half block has no partner in this matrix, so the two \
                             DOF orders cannot be paired — the symmetry declaration and the \
                             blocks disagree"
                                .into(),
                        ));
                    };
                    let p = self.iter().nth(j).expect("index from position").read();
                    let p_rows = {
                        let g = p.row_support().read();
                        p.row_dof_keys_with(&g, &slot_of)
                    };
                    let p_cols = {
                        let g = p.col_support().read();
                        p.col_dof_keys_with(&g, &slot_of)
                    };
                    conjugate_lengths(a_rows.len(), p_cols.len(), "a Half pair")?;
                    conjugate_lengths(p_rows.len(), a_cols.len(), "a Half pair")?;
                    for (&r, &c) in a_rows.iter().zip(p_cols.iter()) {
                        push_conjugate(
                            &mut seen_row,
                            &mut seen_col,
                            &mut out_row,
                            &mut out_col,
                            vars,
                            r,
                            c,
                        )?;
                    }
                    for (&r, &c) in p_rows.iter().zip(a_cols.iter()) {
                        push_conjugate(
                            &mut seen_row,
                            &mut seen_col,
                            &mut out_row,
                            &mut out_col,
                            vars,
                            r,
                            c,
                        )?;
                    }
                    consumed[j] = true;
                }
            }
        }

        if let Some(first) = self.iter().next() {
            let coords_h = first.read().coords();
            if let Some(perm) = coords_h.read().permutation() {
                // Sorted as **pairs**, on the row's node — the conjugate shares
                // it — so the two sides cannot drift apart. Stable, so a node's
                // variables keep their relative order.
                let mut pairs: Vec<(DofKey, DofKey)> = out_row.into_iter().zip(out_col).collect();
                pairs.par_sort_by_key(|&(r, _)| perm[dof_node(r).0 as usize]);
                (out_row, out_col) = pairs.into_iter().unzip();
            }
        }
        Ok((out_row, out_col))
    }

    /// Materialise packed keys into `(node, variable name)` pairs.
    fn name_dofs(keys: &[DofKey], vars: &[String]) -> Vec<NamedDof> {
        keys.iter()
            .map(|&k| (dof_node(k), vars[dof_var(k) as usize].clone()))
            .collect()
    }

    /// Map every block's **local** triplets to global `(row, col, value)`
    /// arrays via a per-block translation table (built once from the global DOF
    /// maps). The remap is index-preserving, so the concatenated stream — blocks
    /// in order, entries in COO order — matches the old serial scatter. The
    /// per-block remap runs in parallel. O(total block DOFs + nnz), no per-entry
    /// search.
    fn build_global_triplets(
        &self,
        vars: &[String],
        row_keys: &[DofKey],
        col_keys: &[DofKey],
    ) -> Vec<(usize, usize, f64)> {
        let slot_of: HashMap<String, u32> = vars
            .iter()
            .cloned()
            .enumerate()
            .map(|(i, v)| (v, i as u32))
            .collect();
        let row_map: HashMap<DofKey, usize> =
            row_keys.iter().enumerate().map(|(i, &k)| (k, i)).collect();
        let col_map: HashMap<DofKey, usize> =
            col_keys.iter().enumerate().map(|(i, &k)| (k, i)).collect();
        let mut out: Vec<(usize, usize, f64)> = Vec::new();
        for h in self {
            let sub = h.read();
            // local DOF index → global index (the "simple remap").
            let trow: Vec<usize> = sub
                .row_dof_keys(&slot_of)
                .iter()
                .map(|k| row_map[k])
                .collect();
            let tcol: Vec<usize> = sub
                .col_dof_keys(&slot_of)
                .iter()
                .map(|k| col_map[k])
                .collect();
            let (lr, lc, lv) = sub.local_coo_arrays();
            let factor = sub.factor();
            let block: Vec<(usize, usize, f64)> = (0..lv.len())
                .into_par_iter()
                .with_min_len(MIN_PARALLEL_LEN)
                .map(|k| (trow[lr[k]], tcol[lc[k]], lv[k] * factor))
                .collect();
            if out.is_empty() {
                out = block;
            } else {
                out.extend(block);
            }
        }
        out
    }

    // ── Inspection (always available) ───────────────────────────────────

    /// Whether the assembled matrix satisfies `A[i][j] == A[j][i]`, by adding up
    /// what its blocks [declare](Symmetry). Vacuously true for an empty aggregate.
    ///
    /// A block declaring [`Full`](Symmetry::Full) carries its own symmetry. A
    /// [`Half`](Symmetry::Half) carries only one side of one, so the aggregate
    /// must find the other: among the blocks sharing a [`PairId`], the two
    /// members — told apart by its low bit — must be present **in equal,
    /// non-zero numbers**.
    ///
    /// Counting the members rather than the blocks is what lets a constraint
    /// declared twice (four blocks, two of each) stand, while a pair broken by
    /// [`Aggregate::subset`] (two blocks, both the same member) falls. A bare
    /// "exactly two" would lose the first; a parity check would accept the second.
    ///
    /// Blocks are a handful, so the tally lives in one small `Vec` — and this runs
    /// once when a matrix is about to be solved, never inside a loop.
    ///
    /// ```
    /// # use pyrucast::models::symmetry::MaterialSymmetry;
    /// # use pyrucast::aggregate::Aggregate;
    /// # use pyrucast::atoms::{ElementType, Node};
    /// # use pyrucast::containers::finite_element_space::FiniteElementSpace;
    /// # use pyrucast::containers::matrix::Matrix;
    /// # use pyrucast::containers::mesh::{Mesh, SubMesh};
    /// # use pyrucast::containers::model::Model;
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # use pyrucast::ops::{element_field, matrix};
    /// # use pyrucast::ops::model;
    /// # let coords = Handle::new(Coords::new(1).unwrap());
    /// # let a = Node::create_in(coords.clone(), &[0.0]).unwrap();
    /// # let b = Node::create_in(coords.clone(), &[1.0]).unwrap();
    /// # let mut mesh = Mesh::from_submesh(SubMesh::new(coords, ElementType::SEG2));
    /// # mesh.add_cell(&[a.id(), b.id()]).unwrap();
    /// # let fes = FiniteElementSpace::lagrange1(&mesh).unwrap();
    /// # let model = model::heat_conduction(&fes, MaterialSymmetry::Isotropic).unwrap();
    /// # let materials = element_field::material_field(&model, &[("k", 1.0)]).unwrap();
    /// # let k = matrix::stiffness(&model, &materials).unwrap();
    /// // A Galerkin stiffness is symmetric, and its Dirichlet's two rectangular
    /// // blocks are a pair — so the aggregate concludes it is.
    /// assert!(k.symmetric());
    /// ```
    pub fn symmetric(&self) -> bool {
        // One entry per pair met: its identity with the low bit cleared, and how
        // many blocks of each member it has been handed.
        let mut pairs: Vec<(PairId, [usize; 2])> = Vec::new();
        for h in self {
            match h.read().symmetry() {
                Symmetry::Full => {}
                Symmetry::None => return false,
                Symmetry::Half(id) => {
                    let (base, member) = (id & !1, (id & 1) as usize);
                    match pairs.iter_mut().find(|(b, _)| *b == base) {
                        Some((_, seen)) => seen[member] += 1,
                        None => {
                            let mut seen = [0usize; 2];
                            seen[member] = 1;
                            pairs.push((base, seen));
                        }
                    }
                }
            }
        }
        if pairs.iter().any(|(_, seen)| seen[0] != seen[1]) {
            return false;
        }
        debug_assert!(
            self.pairs_are_mutual_transposes(),
            "a Half group holds blocks that are not each other's transpose — \
             two distinct pairs hashed alike, or a pair was minted wrongly"
        );
        true
    }

    /// Every `Half` group holds blocks whose supports and variables cross — the
    /// structural half of what `Half` claims.
    ///
    /// Only a `debug_assert!` calls this. It cannot check the low bit, which
    /// encodes a producer's choice rather than a fact, and it is not meant to
    /// stand between a hash collision and a wrong answer in release: it catches a
    /// pair minted wrongly while that mistake is still cheap to fix.
    fn pairs_are_mutual_transposes(&self) -> bool {
        let halves: Vec<_> = self
            .iter()
            .filter_map(|h| match h.read().symmetry() {
                Symmetry::Half(id) => Some((id & !1, h)),
                _ => None,
            })
            .collect();
        halves.iter().all(|(base, h)| {
            let a = h.read();
            halves.iter().any(|(other_base, g)| {
                if other_base != base || Handle::same_object(h, g) {
                    return false;
                }
                let b = g.read();
                // Only the **supports** cross. The variable names do not: the
                // transpose swaps the dual and primal *roles*, and a constraint
                // gives those roles different names on each side (`imposed`
                // against `lambda` at the multiplier). There is nothing to
                // compare there.
                Handle::same_object(a.row_support(), b.col_support())
                    && Handle::same_object(a.col_support(), b.row_support())
            })
        })
    }

    /// The largest `|v|` among the retained assembled coefficients —
    /// the max norm, not the infinity norm, which sums each row. `dual_vars`
    /// filters the rows, `primal_vars` the columns (the dual and primal
    /// variable names a block declares); a name the matrix does not carry is
    /// ignored, and an empty list keeps nothing.
    /// `None` on one side pools that side entirely. The values read are the
    /// assembled ones: what several cells contribute to the same coefficient
    /// is already summed there. One undefined value (NaN) makes the norm
    /// undefined.
    ///
    /// Only the norm `0` is implemented; any other `order` raises. Requires an
    /// assembled matrix, as every read of the values does.
    ///
    /// ```
    /// # use pyrucast::models::symmetry::MaterialSymmetry;
    /// # use pyrucast::aggregate::Aggregate;
    /// # use pyrucast::atoms::{ElementType, Node};
    /// # use pyrucast::containers::finite_element_space::FiniteElementSpace;
    /// # use pyrucast::containers::matrix::Matrix;
    /// # use pyrucast::containers::mesh::{Mesh, SubMesh};
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # use pyrucast::models::RelationSense;
    /// # use pyrucast::ops::{element_field, matrix, mesh, model};
    /// # let coords = Handle::new(Coords::new(1).unwrap());
    /// # let a = Node::create_in(coords.clone(), &[0.0]).unwrap();
    /// # let b = Node::create_in(coords.clone(), &[1.0]).unwrap();
    /// # let mut sm = Mesh::from_submesh(SubMesh::new(coords, ElementType::SEG2));
    /// # sm.add_cell(&[a.id(), b.id()]).unwrap();
    /// # let fes = FiniteElementSpace::lagrange1(&sm).unwrap();
    /// # let clamp = mesh::poi1_from_nodes(&[a.clone()]).unwrap();
    /// # let conduction = model::heat_conduction(&fes, MaterialSymmetry::Isotropic)?;
    /// # let system = conduction.union(&model::dirichlet(&clamp, &conduction, "T", RelationSense::Equality)?)?;
    /// # let materials = element_field::material_field(&system, &[("k", 1.0)])?;
    /// # let k = matrix::stiffness(&system, &materials)?;
    /// // Without a filter: the largest |v| read on the dense matrix.
    /// let m = k.to_dmatrix()?;
    /// let max_abs = m.iter().map(|v| v.abs()).fold(0.0, f64::max);
    /// assert_eq!(k.norm(0, None, None)?, max_abs);
    /// // With a filter: the same maximum over the rows the name selects.
    /// let entries = k.iter_entries()?;
    /// let max_on_rows = |name: &str| {
    ///     entries
    ///         .iter()
    ///         .filter(|(_, row_var, _, _, _)| row_var == name)
    ///         .map(|(_, _, _, _, v)| v.abs())
    ///         .fold(0.0, f64::max)
    /// };
    /// assert_eq!(k.norm(0, Some(&["imposed"]), None)?, max_on_rows("imposed"));
    /// // A name the matrix does not carry is ignored; an empty list keeps nothing.
    /// assert_eq!(k.norm(0, Some(&["q", "absent"]), None)?, max_on_rows("q"));
    /// assert_eq!(k.norm(0, Some(&[]), None)?, 0.0);
    /// // A matrix without blocks has no value either.
    /// assert_eq!(Matrix::empty().norm(0, None, None)?, 0.0);
    /// // Any other norm raises.
    /// assert!(k.norm(2, None, None).is_err());
    /// # Ok::<(), pyrucast::PyrucastError>(())
    /// ```
    pub fn norm(
        &self,
        order: u32,
        dual_vars: Option<&[&str]>,
        primal_vars: Option<&[&str]>,
    ) -> Result<f64> {
        if order != 0 {
            return Err(PyrucastError::Message(
                "Matrix::norm: only the norm 0 is implemented for matrices".into(),
            ));
        }
        if self.is_empty() {
            return Ok(0.0);
        }
        let (offsets, cols, values) = self.csr_arrays()?;
        if dual_vars.is_none() && primal_vars.is_none() {
            // No filter: the values read flat.
            return Ok(values
                .par_iter()
                .with_min_len(MIN_PARALLEL_LEN)
                .map(|v| v.abs())
                .reduce(|| 0.0, max_or_nan));
        }
        // The filters become row and column masks, resolved once: each row's
        // walk below carries no name comparison. A name absent from the table
        // is ignored, as a field's component filter does.
        let vars = self.dof_vars();
        let mask = |keys: &DofOrder, wanted: Option<&[&str]>| -> Vec<bool> {
            match wanted {
                None => vec![true; keys.len()],
                Some(names) => keys
                    .iter()
                    .map(|k| names.contains(&vars[dof_var(*k) as usize].as_str()))
                    .collect(),
            }
        };
        let rows = self.row_dof_keys()?;
        let columns = self.col_dof_keys()?;
        let (row_keep, col_keep) = (mask(&rows, dual_vars), mask(&columns, primal_vars));
        Ok((0..offsets.len() - 1)
            .into_par_iter()
            .with_min_len(MIN_PARALLEL_LEN)
            .map(|r| {
                if !row_keep[r] {
                    return 0.0;
                }
                (offsets[r]..offsets[r + 1])
                    .filter(|&j| col_keep[cols[j]])
                    .map(|j| values[j].abs())
                    .fold(0.0, max_or_nan)
            })
            .reduce(|| 0.0, max_or_nan))
    }

    /// Whether a block **holds** inequality relation rows
    /// ([`SubMatrix::row_sense`]): one that declares a sense on an empty support
    /// has nothing to decide. This is what sends a solve down the
    /// active-set path. Read off the blocks, no assembly needed.
    pub(crate) fn has_inequality(&self) -> bool {
        self.iter().any(|h| {
            let b = h.read();
            b.row_sense != RelationSense::Equality
                && b.dual_vars.iter().any(|v| v == IMPOSED)
                && b.n_rows() > 0
        })
    }

    /// The sense of every **inequality** relation row, keyed by its multiplier
    /// node — the row `(node, imposed)`. A relation row absent from the map is
    /// an equation.
    pub(crate) fn inequality_senses(&self) -> HashMap<NodeId, RelationSense> {
        let mut senses = HashMap::new();
        for h in self {
            let b = h.read();
            if b.row_sense == RelationSense::Equality || !b.dual_vars.iter().any(|v| v == IMPOSED) {
                continue;
            }
            for &node in b.row_support.read().connectivity() {
                senses.insert(node, b.row_sense);
            }
        }
        senses
    }

    /// Union of all row DOFs across blocks, in first-seen order.
    /// If assembled, returns the assembled order (consistent with the CSR).
    ///
    /// ```
    /// # use pyrucast::models::symmetry::MaterialSymmetry;
    /// # use pyrucast::aggregate::Aggregate;
    /// # use pyrucast::atoms::{ElementType, Node};
    /// # use pyrucast::containers::finite_element_space::FiniteElementSpace;
    /// # use pyrucast::containers::matrix::Matrix;
    /// # use pyrucast::containers::mesh::{Mesh, SubMesh};
    /// # use pyrucast::containers::model::Model;
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # use pyrucast::ops::{element_field, matrix};
    /// # use pyrucast::ops::model;
    /// # let coords = Handle::new(Coords::new(1).unwrap());
    /// # let a = Node::create_in(coords.clone(), &[0.0]).unwrap();
    /// # let b = Node::create_in(coords.clone(), &[1.0]).unwrap();
    /// # let mut mesh = Mesh::from_submesh(SubMesh::new(coords, ElementType::SEG2));
    /// # mesh.add_cell(&[a.id(), b.id()]).unwrap();
    /// # let fes = FiniteElementSpace::lagrange1(&mesh).unwrap();
    /// # let model = model::heat_conduction(&fes, MaterialSymmetry::Isotropic).unwrap();
    /// # let materials = element_field::material_field(&model, &[("k", 1.0)]).unwrap();
    /// # let k = matrix::stiffness(&model, &materials).unwrap();
    /// // A row DOF: (node, **dual** variable).
    /// let rows = k.row_dofs().unwrap();
    /// assert_eq!(rows.len(), k.n_rows().unwrap());
    /// assert_eq!(rows[0].1, "q");
    /// ```
    pub fn row_dofs(&self) -> Result<Vec<NamedDof>> {
        let vars = self.dof_vars();
        Ok(Self::name_dofs(&self.row_dof_keys()?, &vars))
    }

    /// Union of all column DOFs across blocks, in first-seen order.
    /// If assembled, returns the assembled order (consistent with the CSR).
    ///
    /// ```
    /// # use pyrucast::models::symmetry::MaterialSymmetry;
    /// # use pyrucast::aggregate::Aggregate;
    /// # use pyrucast::atoms::{ElementType, Node};
    /// # use pyrucast::containers::finite_element_space::FiniteElementSpace;
    /// # use pyrucast::containers::matrix::Matrix;
    /// # use pyrucast::containers::mesh::{Mesh, SubMesh};
    /// # use pyrucast::containers::model::Model;
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # use pyrucast::ops::{element_field, matrix};
    /// # use pyrucast::ops::model;
    /// # let coords = Handle::new(Coords::new(1).unwrap());
    /// # let a = Node::create_in(coords.clone(), &[0.0]).unwrap();
    /// # let b = Node::create_in(coords.clone(), &[1.0]).unwrap();
    /// # let mut mesh = Mesh::from_submesh(SubMesh::new(coords, ElementType::SEG2));
    /// # mesh.add_cell(&[a.id(), b.id()]).unwrap();
    /// # let fes = FiniteElementSpace::lagrange1(&mesh).unwrap();
    /// # let model = model::heat_conduction(&fes, MaterialSymmetry::Isotropic).unwrap();
    /// # let materials = element_field::material_field(&model, &[("k", 1.0)]).unwrap();
    /// # let k = matrix::stiffness(&model, &materials).unwrap();
    /// // A column DOF: (node, **primal** variable).
    /// assert_eq!(k.col_dofs().unwrap()[0].1, "T");
    /// ```
    pub fn col_dofs(&self) -> Result<Vec<NamedDof>> {
        let vars = self.dof_vars();
        Ok(Self::name_dofs(&self.col_dof_keys()?, &vars))
    }

    /// The matrix's **variable name table** — the names a [`DofKey`]'s slot
    /// indexes. Interned once, rows and columns together.
    ///
    /// ```
    /// # use pyrucast::models::symmetry::MaterialSymmetry;
    /// # use pyrucast::aggregate::Aggregate;
    /// # use pyrucast::atoms::{ElementType, Node};
    /// # use pyrucast::containers::finite_element_space::FiniteElementSpace;
    /// # use pyrucast::containers::matrix::{dof_node, dof_var, Matrix};
    /// # use pyrucast::containers::mesh::{Mesh, SubMesh};
    /// # use pyrucast::containers::model::Model;
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # use pyrucast::ops::{element_field, matrix};
    /// # use pyrucast::ops::model;
    /// # let coords = Handle::new(Coords::new(1).unwrap());
    /// # let a = Node::create_in(coords.clone(), &[0.0]).unwrap();
    /// # let b = Node::create_in(coords.clone(), &[1.0]).unwrap();
    /// # let mut mesh = Mesh::from_submesh(SubMesh::new(coords, ElementType::SEG2));
    /// # mesh.add_cell(&[a.id(), b.id()]).unwrap();
    /// # let fes = FiniteElementSpace::lagrange1(&mesh).unwrap();
    /// # let model = model::heat_conduction(&fes, MaterialSymmetry::Isotropic).unwrap();
    /// # let materials = element_field::material_field(&model, &[("k", 1.0)]).unwrap();
    /// # let k = matrix::stiffness(&model, &materials).unwrap();
    /// // The compact form and the named form say the same thing: names are
    /// // live in the table, the key carries only their index.
    /// let names = k.dof_vars();
    /// let keys = k.row_dof_keys()?;
    /// let named = k.row_dofs()?;
    /// assert_eq!(dof_node(keys[0]), named[0].0);
    /// assert_eq!(names[dof_var(keys[0]) as usize], named[0].1);
    /// # Ok::<(), pyrucast::PyrucastError>(())
    /// ```
    pub fn dof_vars(&self) -> std::sync::Arc<Vec<String>> {
        if let Some(a) = &self.assembled {
            return a.vars.clone();
        }
        std::sync::Arc::new(self.field_names())
    }

    /// Row DOFs as packed [`DofKey`]s, in CSR row order — the numbering the
    /// assembler and the solver index with.
    ///
    /// ```
    /// # use pyrucast::models::symmetry::MaterialSymmetry;
    /// # use pyrucast::aggregate::Aggregate;
    /// # use pyrucast::atoms::{ElementType, Node};
    /// # use pyrucast::containers::finite_element_space::FiniteElementSpace;
    /// # use pyrucast::containers::matrix::{dof_node, dof_var, Matrix};
    /// # use pyrucast::containers::mesh::{Mesh, SubMesh};
    /// # use pyrucast::containers::model::Model;
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # use pyrucast::ops::{element_field, matrix};
    /// # use pyrucast::ops::model;
    /// # let coords = Handle::new(Coords::new(1).unwrap());
    /// # let a = Node::create_in(coords.clone(), &[0.0]).unwrap();
    /// # let b = Node::create_in(coords.clone(), &[1.0]).unwrap();
    /// # let mut mesh = Mesh::from_submesh(SubMesh::new(coords, ElementType::SEG2));
    /// # mesh.add_cell(&[a.id(), b.id()]).unwrap();
    /// # let fes = FiniteElementSpace::lagrange1(&mesh).unwrap();
    /// # let model = model::heat_conduction(&fes, MaterialSymmetry::Isotropic).unwrap();
    /// # let materials = element_field::material_field(&model, &[("k", 1.0)]).unwrap();
    /// # let k = matrix::stiffness(&model, &materials).unwrap();
    /// // The compact form of a row DOF: the node, and the index of the
    /// // dual name in the table — not the name itself.
    /// let keys = k.row_dof_keys()?;
    /// assert_eq!(dof_node(keys[0]), a.id());
    /// assert_eq!(k.dof_vars()[dof_var(keys[0]) as usize], "q");
    /// # Ok::<(), pyrucast::PyrucastError>(())
    /// ```
    pub fn row_dof_keys(&self) -> Result<DofOrder> {
        if let Some(a) = &self.assembled {
            return Ok(a.row_keys.clone());
        }
        Ok(self.dof_key_orders()?.0)
    }

    /// Both DOF orders at once — what a caller needing the two should ask for.
    ///
    /// The two are usually built in a single conjugate walk, so asking for them
    /// separately would run that walk twice for one half of its result each time.
    pub(crate) fn dof_key_orders(&self) -> Result<(DofOrder, DofOrder)> {
        if let Some(a) = &self.assembled {
            return Ok((a.row_keys.clone(), a.col_keys.clone()));
        }
        let vars = self.field_names();
        let (row, col) = self.dof_orders(&vars)?;
        Ok((std::sync::Arc::new(row), std::sync::Arc::new(col)))
    }

    /// Column DOFs as packed [`DofKey`]s, in CSR column order — the column twin
    /// of [`row_dof_keys`](Self::row_dof_keys).
    ///
    /// ```
    /// # use pyrucast::models::symmetry::MaterialSymmetry;
    /// # use pyrucast::aggregate::Aggregate;
    /// # use pyrucast::atoms::{ElementType, Node};
    /// # use pyrucast::containers::finite_element_space::FiniteElementSpace;
    /// # use pyrucast::containers::matrix::{dof_node, dof_var, Matrix};
    /// # use pyrucast::containers::mesh::{Mesh, SubMesh};
    /// # use pyrucast::containers::model::Model;
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # use pyrucast::ops::{element_field, matrix};
    /// # use pyrucast::ops::model;
    /// # let coords = Handle::new(Coords::new(1).unwrap());
    /// # let a = Node::create_in(coords.clone(), &[0.0]).unwrap();
    /// # let b = Node::create_in(coords.clone(), &[1.0]).unwrap();
    /// # let mut mesh = Mesh::from_submesh(SubMesh::new(coords, ElementType::SEG2));
    /// # mesh.add_cell(&[a.id(), b.id()]).unwrap();
    /// # let fes = FiniteElementSpace::lagrange1(&mesh).unwrap();
    /// # let model = model::heat_conduction(&fes, MaterialSymmetry::Isotropic).unwrap();
    /// # let materials = element_field::material_field(&model, &[("k", 1.0)]).unwrap();
    /// # let k = matrix::stiffness(&model, &materials).unwrap();
    /// // Same shape on the column side, over the **primal** variables.
    /// let keys = k.col_dof_keys()?;
    /// assert_eq!(dof_node(keys[0]), a.id());
    /// assert_eq!(k.dof_vars()[dof_var(keys[0]) as usize], "T");
    /// # Ok::<(), pyrucast::PyrucastError>(())
    /// ```
    pub fn col_dof_keys(&self) -> Result<DofOrder> {
        if let Some(a) = &self.assembled {
            return Ok(a.col_keys.clone());
        }
        Ok(self.dof_key_orders()?.1)
    }

    /// Union of all field names (dual + primal) across blocks.
    ///
    /// ```
    /// # use pyrucast::models::symmetry::MaterialSymmetry;
    /// # use pyrucast::aggregate::Aggregate;
    /// # use pyrucast::atoms::{ElementType, Node};
    /// # use pyrucast::containers::finite_element_space::FiniteElementSpace;
    /// # use pyrucast::containers::matrix::Matrix;
    /// # use pyrucast::containers::mesh::{Mesh, SubMesh};
    /// # use pyrucast::containers::model::Model;
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # use pyrucast::ops::{element_field, matrix};
    /// # use pyrucast::ops::model;
    /// # let coords = Handle::new(Coords::new(1).unwrap());
    /// # let a = Node::create_in(coords.clone(), &[0.0]).unwrap();
    /// # let b = Node::create_in(coords.clone(), &[1.0]).unwrap();
    /// # let mut mesh = Mesh::from_submesh(SubMesh::new(coords, ElementType::SEG2));
    /// # mesh.add_cell(&[a.id(), b.id()]).unwrap();
    /// # let fes = FiniteElementSpace::lagrange1(&mesh).unwrap();
    /// # let model = model::heat_conduction(&fes, MaterialSymmetry::Isotropic).unwrap();
    /// # let materials = element_field::material_field(&model, &[("k", 1.0)]).unwrap();
    /// # let k = matrix::stiffness(&model, &materials).unwrap();
    /// // interned once only, rows and columns together.
    /// let names = k.field_names();
    /// assert!(names.contains(&"T".to_string()) && names.contains(&"q".to_string()));
    /// ```
    ///
    /// ```
    /// # use pyrucast::models::symmetry::MaterialSymmetry;
    /// # use pyrucast::aggregate::Aggregate;
    /// # use pyrucast::atoms::{ElementType, Node};
    /// # use pyrucast::containers::finite_element_space::FiniteElementSpace;
    /// # use pyrucast::containers::matrix::Matrix;
    /// # use pyrucast::containers::mesh::{Mesh, SubMesh};
    /// # use pyrucast::containers::model::Model;
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # use pyrucast::ops::{element_field, matrix};
    /// # use pyrucast::ops::model;
    /// # let coords = Handle::new(Coords::new(1).unwrap());
    /// # let a = Node::create_in(coords.clone(), &[0.0]).unwrap();
    /// # let b = Node::create_in(coords.clone(), &[1.0]).unwrap();
    /// # let mut mesh = Mesh::from_submesh(SubMesh::new(coords, ElementType::SEG2));
    /// # mesh.add_cell(&[a.id(), b.id()]).unwrap();
    /// # let fes = FiniteElementSpace::lagrange1(&mesh).unwrap();
    /// # let model = model::heat_conduction(&fes, MaterialSymmetry::Isotropic).unwrap();
    /// # let materials = element_field::material_field(&model, &[("k", 1.0)]).unwrap();
    /// # let k = matrix::stiffness(&model, &materials).unwrap();
    /// // interned once only, rows and columns together.
    /// let names = k.field_names();
    /// assert!(names.contains(&"T".to_string()) && names.contains(&"q".to_string()));
    /// ```
    pub fn field_names(&self) -> Vec<String> {
        let mut out: Vec<String> = Vec::new();
        for h in self {
            for name in h.read().field_names() {
                if !out.contains(&name) {
                    out.push(name);
                }
            }
        }
        out
    }

    /// Number of distinct row DOFs.
    ///
    /// ```
    /// # use pyrucast::models::symmetry::MaterialSymmetry;
    /// # use pyrucast::aggregate::Aggregate;
    /// # use pyrucast::atoms::{ElementType, Node};
    /// # use pyrucast::containers::finite_element_space::FiniteElementSpace;
    /// # use pyrucast::containers::matrix::Matrix;
    /// # use pyrucast::containers::mesh::{Mesh, SubMesh};
    /// # use pyrucast::containers::model::Model;
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # use pyrucast::ops::{element_field, matrix};
    /// # use pyrucast::ops::model;
    /// # let coords = Handle::new(Coords::new(1).unwrap());
    /// # let a = Node::create_in(coords.clone(), &[0.0]).unwrap();
    /// # let b = Node::create_in(coords.clone(), &[1.0]).unwrap();
    /// # let mut mesh = Mesh::from_submesh(SubMesh::new(coords, ElementType::SEG2));
    /// # mesh.add_cell(&[a.id(), b.id()]).unwrap();
    /// # let fes = FiniteElementSpace::lagrange1(&mesh).unwrap();
    /// # let model = model::heat_conduction(&fes, MaterialSymmetry::Isotropic).unwrap();
    /// # let materials = element_field::material_field(&model, &[("k", 1.0)]).unwrap();
    /// # let k = matrix::stiffness(&model, &materials).unwrap();
    /// assert_eq!(k.n_rows().unwrap(), 2); // two nodes, one dual variable
    /// ```
    pub fn n_rows(&self) -> Result<usize> {
        Ok(self.row_dof_keys()?.len())
    }

    /// Number of distinct column DOFs.
    ///
    /// ```
    /// # use pyrucast::models::symmetry::MaterialSymmetry;
    /// # use pyrucast::aggregate::Aggregate;
    /// # use pyrucast::atoms::{ElementType, Node};
    /// # use pyrucast::containers::finite_element_space::FiniteElementSpace;
    /// # use pyrucast::containers::matrix::Matrix;
    /// # use pyrucast::containers::mesh::{Mesh, SubMesh};
    /// # use pyrucast::containers::model::Model;
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # use pyrucast::ops::{element_field, matrix};
    /// # use pyrucast::ops::model;
    /// # let coords = Handle::new(Coords::new(1).unwrap());
    /// # let a = Node::create_in(coords.clone(), &[0.0]).unwrap();
    /// # let b = Node::create_in(coords.clone(), &[1.0]).unwrap();
    /// # let mut mesh = Mesh::from_submesh(SubMesh::new(coords, ElementType::SEG2));
    /// # mesh.add_cell(&[a.id(), b.id()]).unwrap();
    /// # let fes = FiniteElementSpace::lagrange1(&mesh).unwrap();
    /// # let model = model::heat_conduction(&fes, MaterialSymmetry::Isotropic).unwrap();
    /// # let materials = element_field::material_field(&model, &[("k", 1.0)]).unwrap();
    /// # let k = matrix::stiffness(&model, &materials).unwrap();
    /// assert_eq!(k.n_cols().unwrap(), 2);
    /// ```
    pub fn n_cols(&self) -> Result<usize> {
        Ok(self.col_dof_keys()?.len())
    }

    /// Total COO entries stored across all blocks (counting duplicates).
    ///
    /// ```
    /// # use pyrucast::models::symmetry::MaterialSymmetry;
    /// # use pyrucast::aggregate::Aggregate;
    /// # use pyrucast::atoms::{ElementType, Node};
    /// # use pyrucast::containers::finite_element_space::FiniteElementSpace;
    /// # use pyrucast::containers::matrix::Matrix;
    /// # use pyrucast::containers::mesh::{Mesh, SubMesh};
    /// # use pyrucast::containers::model::Model;
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # use pyrucast::ops::{element_field, matrix};
    /// # use pyrucast::ops::model;
    /// # let coords = Handle::new(Coords::new(1).unwrap());
    /// # let a = Node::create_in(coords.clone(), &[0.0]).unwrap();
    /// # let b = Node::create_in(coords.clone(), &[1.0]).unwrap();
    /// # let mut mesh = Mesh::from_submesh(SubMesh::new(coords, ElementType::SEG2));
    /// # mesh.add_cell(&[a.id(), b.id()]).unwrap();
    /// # let fes = FiniteElementSpace::lagrange1(&mesh).unwrap();
    /// # let model = model::heat_conduction(&fes, MaterialSymmetry::Isotropic).unwrap();
    /// # let materials = element_field::material_field(&model, &[("k", 1.0)]).unwrap();
    /// # let k = matrix::stiffness(&model, &materials).unwrap();
    /// // Counts the entries **stored** in the blocks. A *computed* block — what
    /// // `stiffness` produces — stores none: its values are born at assembly
    /// // time and live in the global CSR.
    /// assert_eq!(k.entry_count(), 0);
    /// assert_eq!(k.to_csr().unwrap().nnz(), 4); // the CSR does carry them
    /// ```
    pub fn entry_count(&self) -> usize {
        let mut total = 0usize;
        for h in self {
            total += h.read().entry_count();
        }
        total
    }

    /// Heap bytes this matrix holds, estimated — what a big model actually
    /// spends before it reaches the solver.
    ///
    /// The assembled CSR dominates: per non-zero, a column index and a value,
    /// plus one offset per row and the packed DOF key of each row and column.
    /// The blocks' own entries ([`SubMatrix::memory_bytes`]) are added to it;
    /// a matrix straight out of [`stiffness`](crate::ops::matrix::stiffness)
    /// carries none, its blocks being computed.
    ///
    /// **What it cannot count: the factorization.** It is the largest of all —
    /// twenty to sixty-five times the matrix — but faer keeps the size of its
    /// factors private, so it is out of reach here.
    ///
    /// ```
    /// # use pyrucast::models::symmetry::MaterialSymmetry;
    /// # use pyrucast::atoms::{ElementType, Node};
    /// # use pyrucast::containers::finite_element_space::FiniteElementSpace;
    /// # use pyrucast::containers::mesh::{Mesh, SubMesh};
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # use pyrucast::ops::{element_field, matrix, model};
    /// # let coords = Handle::new(Coords::new(1).unwrap());
    /// # let a = Node::create_in(coords.clone(), &[0.0]).unwrap();
    /// # let b = Node::create_in(coords.clone(), &[1.0]).unwrap();
    /// # let mut mesh = Mesh::from_submesh(SubMesh::new(coords, ElementType::SEG2));
    /// # mesh.add_cell(&[a.id(), b.id()]).unwrap();
    /// # let fes = FiniteElementSpace::lagrange1(&mesh).unwrap();
    /// # let model = model::heat_conduction(&fes, MaterialSymmetry::Isotropic).unwrap();
    /// # let materials = element_field::material_field(&model, &[("k", 1.0)]).unwrap();
    /// let k = matrix::stiffness(&model, &materials)?;
    /// // At least an index and a value per non-zero, counted independently on
    /// // the CSR itself.
    /// assert!(k.memory_bytes() >= k.to_csr()?.nnz() * 16);
    /// # Ok::<(), pyrucast::PyrucastError>(())
    /// ```
    pub fn memory_bytes(&self) -> usize {
        let mut total = 0usize;
        for h in self {
            total += h.read().memory_bytes();
        }
        if let Some(a) = &self.assembled {
            let word = std::mem::size_of::<usize>();
            total += a.csr.row_offsets.len() * word
                + a.csr.col_indices.len() * word
                + a.csr.values.len() * std::mem::size_of::<f64>()
                + (a.row_keys.len() + a.col_keys.len()) * std::mem::size_of::<DofKey>();
        }
        total
    }

    /// Sum of contributions at `(row, col)` across every block.
    ///
    /// **Errors**: an unassembled matrix carrying a computed block — its values
    /// do not exist until it is assembled.
    ///
    /// ```
    /// # use pyrucast::models::symmetry::MaterialSymmetry;
    /// # use pyrucast::aggregate::Aggregate;
    /// # use pyrucast::atoms::{ElementType, Node};
    /// # use pyrucast::containers::finite_element_space::FiniteElementSpace;
    /// # use pyrucast::containers::matrix::Matrix;
    /// # use pyrucast::containers::mesh::{Mesh, SubMesh};
    /// # use pyrucast::containers::model::Model;
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # use pyrucast::ops::{element_field, matrix};
    /// # use pyrucast::ops::model;
    /// # let coords = Handle::new(Coords::new(1).unwrap());
    /// # let a = Node::create_in(coords.clone(), &[0.0]).unwrap();
    /// # let b = Node::create_in(coords.clone(), &[1.0]).unwrap();
    /// # let mut mesh = Mesh::from_submesh(SubMesh::new(coords, ElementType::SEG2));
    /// # mesh.add_cell(&[a.id(), b.id()]).unwrap();
    /// # let fes = FiniteElementSpace::lagrange1(&mesh).unwrap();
    /// # let model = model::heat_conduction(&fes, MaterialSymmetry::Isotropic).unwrap();
    /// # let materials = element_field::material_field(&model, &[("k", 1.0)]).unwrap();
    /// # let k = matrix::stiffness(&model, &materials).unwrap();
    /// // Un SEG2 de longueur 1, k = 1 : K = [[1, -1], [-1, 1]].
    /// assert_eq!(k.get(a.id(), "q", a.id(), "T")?, 1.0);
    /// assert_eq!(k.get(a.id(), "q", b.id(), "T")?, -1.0);
    /// // A coordinate absent from the pattern is zero: reading does not raise.
    /// assert_eq!(k.get(a.id(), "q", a.id(), "absent")?, 0.0);
    /// # Ok::<(), pyrucast::PyrucastError>(())
    /// ```
    pub fn get(
        &self,
        row_node: NodeId,
        row_field: &str,
        col_node: NodeId,
        col_field: &str,
    ) -> Result<f64> {
        // When assembled, the CSR is the source of truth — and the only place a
        // *computed* block's values live (its COO is empty). Fall back to the
        // per-block COO sum only for an unassembled (literal) matrix.
        if let Some(a) = &self.assembled {
            let slot = |name: &str| a.vars.iter().position(|v| v == name).map(|i| i as u32);
            let find = |keys: &[DofKey], node: NodeId, name: &str| {
                slot(name).and_then(|s| keys.iter().position(|&k| k == dof_key(node, s)))
            };
            let r = find(&a.row_keys, row_node, row_field);
            let c = find(&a.col_keys, col_node, col_field);
            return Ok(match (r, c) {
                (Some(r), Some(c)) => a.csr.slot(r, c).map_or(0.0, |k| a.csr.values[k]),
                _ => 0.0,
            });
        }
        self.check_no_unassembled_computed("get")?;
        let mut total = 0.0;
        for h in self {
            total += h.read().get(row_node, row_field, col_node, col_field)?;
        }
        Ok(total)
    }

    /// Every entry, as `(row node, dual var, column node, primal var, value)`:
    /// the values [`get`](Self::get) reads. An assembled matrix lists its
    /// assembled values, row by row in its row order; an unassembled one lists
    /// the entries written in its blocks, block by block in insertion order, a
    /// coordinate written twice appearing twice.
    ///
    /// **Errors**: an unassembled matrix carrying a computed block, as for
    /// [`get`](Self::get).
    ///
    /// ```
    /// # use pyrucast::models::symmetry::MaterialSymmetry;
    /// # use pyrucast::aggregate::Aggregate;
    /// # use pyrucast::atoms::{ElementType, Node};
    /// # use pyrucast::containers::finite_element_space::FiniteElementSpace;
    /// # use pyrucast::containers::matrix::Matrix;
    /// # use pyrucast::containers::mesh::{Mesh, SubMesh};
    /// # use pyrucast::containers::model::Model;
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # use pyrucast::ops::{element_field, matrix};
    /// # use pyrucast::ops::model;
    /// # let coords = Handle::new(Coords::new(1).unwrap());
    /// # let a = Node::create_in(coords.clone(), &[0.0]).unwrap();
    /// # let b = Node::create_in(coords.clone(), &[1.0]).unwrap();
    /// # let mut mesh = Mesh::from_submesh(SubMesh::new(coords, ElementType::SEG2));
    /// # mesh.add_cell(&[a.id(), b.id()]).unwrap();
    /// # let fes = FiniteElementSpace::lagrange1(&mesh).unwrap();
    /// # let model = model::heat_conduction(&fes, MaterialSymmetry::Isotropic).unwrap();
    /// # let materials = element_field::material_field(&model, &[("k", 1.0)]).unwrap();
    /// # let k = matrix::stiffness(&model, &materials).unwrap();
    /// // One 5-tuple per value of the assembled matrix, names resolved:
    /// // K = [[1, -1], [-1, 1]], row by row.
    /// let entries = k.iter_entries()?;
    /// assert_eq!(entries.len(), 4);
    /// assert_eq!(entries[1], (a.id(), "q".to_string(), b.id(), "T".to_string(), -1.0));
    /// # Ok::<(), pyrucast::PyrucastError>(())
    /// ```
    pub fn iter_entries(&self) -> Result<Vec<MatrixEntry>> {
        if let Some(a) = &self.assembled {
            let named = |key: DofKey| (dof_node(key), a.vars[dof_var(key) as usize].clone());
            return Ok(a
                .csr
                .triplets()
                .map(|(r, c, v)| {
                    let (row_node, row_var) = named(a.row_keys[r]);
                    let (col_node, col_var) = named(a.col_keys[c]);
                    (row_node, row_var, col_node, col_var, v)
                })
                .collect());
        }
        self.check_no_unassembled_computed("iter_entries")?;
        let mut out = Vec::new();
        for h in self {
            out.extend(h.read().iter_entries()?);
        }
        Ok(out)
    }

    /// Refuse a value read on an unassembled matrix that carries a computed
    /// block: its values do not exist until the matrix is assembled.
    fn check_no_unassembled_computed(&self, what: &str) -> Result<()> {
        if self.assembled.is_none() && self.iter().any(|h| h.read().is_computed()) {
            return Err(PyrucastError::Message(format!(
                "Matrix::{what}: this matrix carries a computed block that was never \
                 assembled, so its values do not exist yet; assemble it first \
                 (m.assemble())"
            )));
        }
        Ok(())
    }

    // ── Solver-facing (require the assembled values) ────────────────────────────────

    /// Assembled CSR, **materialised**. Requires an assembled matrix.
    ///
    /// The assembled state holds the sparsity by `Arc`, shared with the
    /// assembler's memoised pattern, and only the values as its own. Building a
    /// `CsrMatrix` — which owns all three arrays — therefore copies the
    /// sparsity, so ask for one only where that type is genuinely needed; to
    /// read the assembled matrix, [`csr_arrays`](Self::csr_arrays) borrows it.
    ///
    /// ```
    /// # use pyrucast::models::symmetry::MaterialSymmetry;
    /// # use pyrucast::aggregate::Aggregate;
    /// # use pyrucast::atoms::{ElementType, Node};
    /// # use pyrucast::containers::finite_element_space::FiniteElementSpace;
    /// # use pyrucast::containers::matrix::Matrix;
    /// # use pyrucast::containers::mesh::{Mesh, SubMesh};
    /// # use pyrucast::containers::model::Model;
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # use pyrucast::ops::{element_field, matrix};
    /// # use pyrucast::ops::model;
    /// # let coords = Handle::new(Coords::new(1).unwrap());
    /// # let a = Node::create_in(coords.clone(), &[0.0]).unwrap();
    /// # let b = Node::create_in(coords.clone(), &[1.0]).unwrap();
    /// # let mut mesh = Mesh::from_submesh(SubMesh::new(coords, ElementType::SEG2));
    /// # mesh.add_cell(&[a.id(), b.id()]).unwrap();
    /// # let fes = FiniteElementSpace::lagrange1(&mesh).unwrap();
    /// # let model = model::heat_conduction(&fes, MaterialSymmetry::Isotropic).unwrap();
    /// # let materials = element_field::material_field(&model, &[("k", 1.0)]).unwrap();
    /// # let k = matrix::stiffness(&model, &materials).unwrap();
    /// // The CSR **is** the assembled state: borrowed, not rebuilt.
    /// assert_eq!(k.to_csr().unwrap().nnz(), 4);
    /// ```
    pub fn to_csr(&self) -> Result<CsrMatrix<f64>> {
        self.assembled_or_err()?.csr.to_csr()
    }

    /// The assembled CSR **borrowed**: `(row_offsets, col_indices, values)`.
    /// Requires an assembled matrix.
    ///
    /// The reading form of [`to_csr`](Self::to_csr), copying nothing.
    ///
    /// ```
    /// # use pyrucast::models::symmetry::MaterialSymmetry;
    /// # use pyrucast::aggregate::Aggregate;
    /// # use pyrucast::atoms::{ElementType, Node};
    /// # use pyrucast::containers::finite_element_space::FiniteElementSpace;
    /// # use pyrucast::containers::matrix::Matrix;
    /// # use pyrucast::containers::mesh::{Mesh, SubMesh};
    /// # use pyrucast::containers::model::Model;
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # use pyrucast::ops::{element_field, matrix};
    /// # use pyrucast::ops::model;
    /// # let coords = Handle::new(Coords::new(1).unwrap());
    /// # let a = Node::create_in(coords.clone(), &[0.0]).unwrap();
    /// # let b = Node::create_in(coords.clone(), &[1.0]).unwrap();
    /// # let mut mesh = Mesh::from_submesh(SubMesh::new(coords, ElementType::SEG2));
    /// # mesh.add_cell(&[a.id(), b.id()]).unwrap();
    /// # let fes = FiniteElementSpace::lagrange1(&mesh).unwrap();
    /// # let model = model::heat_conduction(&fes, MaterialSymmetry::Isotropic).unwrap();
    /// # let materials = element_field::material_field(&model, &[("k", 1.0)]).unwrap();
    /// # let k = matrix::stiffness(&model, &materials).unwrap();
    /// // The CSR's three arrays, borrowed — nothing is copied.
    /// let (offsets, cols, values) = k.csr_arrays()?;
    /// assert_eq!(offsets.len(), k.n_rows()? + 1);
    /// assert_eq!(cols.len(), values.len());
    /// assert_eq!(values.len(), k.to_csr()?.nnz());
    /// # Ok::<(), pyrucast::PyrucastError>(())
    /// ```
    pub fn csr_arrays(&self) -> Result<(&[usize], &[usize], &[f64])> {
        let a = self.assembled_or_err()?;
        Ok((&a.csr.row_offsets, &a.csr.col_indices, &a.csr.values))
    }

    /// Assembled dense matrix. Requires an assembled matrix.
    ///
    /// ```
    /// # use pyrucast::models::symmetry::MaterialSymmetry;
    /// # use pyrucast::aggregate::Aggregate;
    /// # use pyrucast::atoms::{ElementType, Node};
    /// # use pyrucast::containers::finite_element_space::FiniteElementSpace;
    /// # use pyrucast::containers::matrix::Matrix;
    /// # use pyrucast::containers::mesh::{Mesh, SubMesh};
    /// # use pyrucast::containers::model::Model;
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # use pyrucast::ops::{element_field, matrix};
    /// # use pyrucast::ops::model;
    /// # let coords = Handle::new(Coords::new(1).unwrap());
    /// # let a = Node::create_in(coords.clone(), &[0.0]).unwrap();
    /// # let b = Node::create_in(coords.clone(), &[1.0]).unwrap();
    /// # let mut mesh = Mesh::from_submesh(SubMesh::new(coords, ElementType::SEG2));
    /// # mesh.add_cell(&[a.id(), b.id()]).unwrap();
    /// # let fes = FiniteElementSpace::lagrange1(&mesh).unwrap();
    /// # let model = model::heat_conduction(&fes, MaterialSymmetry::Isotropic).unwrap();
    /// # let materials = element_field::material_field(&model, &[("k", 1.0)]).unwrap();
    /// # let k = matrix::stiffness(&model, &materials).unwrap();
    /// // A nalgebra view (column-major), ready for LU or Cholesky.
    /// let m = k.to_dmatrix().unwrap();
    /// assert_eq!((m.nrows(), m.ncols()), (2, 2));
    /// ```
    pub fn to_dmatrix(&self) -> Result<DMatrix<f64>> {
        let a = self.assembled_or_err()?;
        let nr = a.row_keys.len();
        let nc = a.col_keys.len();
        let mut out = DMatrix::<f64>::zeros(nr, nc);
        for (r, c, v) in a.csr.triplets() {
            out[(r, c)] += v;
        }
        Ok(out)
    }

    /// Assembled COO (rebuilt from the CSR). Requires an assembled matrix.
    ///
    /// ```
    /// # use pyrucast::models::symmetry::MaterialSymmetry;
    /// # use pyrucast::aggregate::Aggregate;
    /// # use pyrucast::atoms::{ElementType, Node};
    /// # use pyrucast::containers::finite_element_space::FiniteElementSpace;
    /// # use pyrucast::containers::matrix::Matrix;
    /// # use pyrucast::containers::mesh::{Mesh, SubMesh};
    /// # use pyrucast::containers::model::Model;
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # use pyrucast::ops::{element_field, matrix};
    /// # use pyrucast::ops::model;
    /// # let coords = Handle::new(Coords::new(1).unwrap());
    /// # let a = Node::create_in(coords.clone(), &[0.0]).unwrap();
    /// # let b = Node::create_in(coords.clone(), &[1.0]).unwrap();
    /// # let mut mesh = Mesh::from_submesh(SubMesh::new(coords, ElementType::SEG2));
    /// # mesh.add_cell(&[a.id(), b.id()]).unwrap();
    /// # let fes = FiniteElementSpace::lagrange1(&mesh).unwrap();
    /// # let model = model::heat_conduction(&fes, MaterialSymmetry::Isotropic).unwrap();
    /// # let materials = element_field::material_field(&model, &[("k", 1.0)]).unwrap();
    /// # let k = matrix::stiffness(&model, &materials).unwrap();
    /// assert_eq!(k.to_coo().unwrap().nnz(), 4);
    /// ```
    pub fn to_coo(&self) -> Result<CooMatrix<f64>> {
        let a = self.assembled_or_err()?;
        let mut coo = CooMatrix::<f64>::new(a.row_keys.len(), a.col_keys.len());
        for (r, c, v) in a.csr.triplets() {
            coo.push(r, c, v);
        }
        Ok(coo)
    }

    /// Assembled CSC. Requires an assembled matrix.
    ///
    /// ```
    /// # use pyrucast::models::symmetry::MaterialSymmetry;
    /// # use pyrucast::aggregate::Aggregate;
    /// # use pyrucast::atoms::{ElementType, Node};
    /// # use pyrucast::containers::finite_element_space::FiniteElementSpace;
    /// # use pyrucast::containers::matrix::Matrix;
    /// # use pyrucast::containers::mesh::{Mesh, SubMesh};
    /// # use pyrucast::containers::model::Model;
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # use pyrucast::ops::{element_field, matrix};
    /// # use pyrucast::ops::model;
    /// # let coords = Handle::new(Coords::new(1).unwrap());
    /// # let a = Node::create_in(coords.clone(), &[0.0]).unwrap();
    /// # let b = Node::create_in(coords.clone(), &[1.0]).unwrap();
    /// # let mut mesh = Mesh::from_submesh(SubMesh::new(coords, ElementType::SEG2));
    /// # mesh.add_cell(&[a.id(), b.id()]).unwrap();
    /// # let fes = FiniteElementSpace::lagrange1(&mesh).unwrap();
    /// # let model = model::heat_conduction(&fes, MaterialSymmetry::Isotropic).unwrap();
    /// # let materials = element_field::material_field(&model, &[("k", 1.0)]).unwrap();
    /// # let k = matrix::stiffness(&model, &materials).unwrap();
    /// assert_eq!(k.to_csc().unwrap().ncols(), 2);
    /// ```
    pub fn to_csc(&self) -> Result<CscMatrix<f64>> {
        Ok(CscMatrix::from(&self.assembled_or_err()?.csr.to_csr()?))
    }

    /// `y = A · x` on the assembled values, `x` and `y` in the assembled column
    /// and row orders — the arithmetic behind [`mul_field`](Self::mul_field).
    pub(crate) fn mul_values(&self, x: &[f64]) -> Result<Vec<f64>> {
        let a = self.assembled_or_err()?;
        // Row-wise SpMV straight on the CSR arrays: each row's dot product is
        // written once, so the result is independent of the thread count.
        let (offsets, cols, vals) = (&a.csr.row_offsets, &a.csr.col_indices, &a.csr.values);
        let mut y = vec![0.0f64; a.csr.nrows()];
        y.par_iter_mut()
            .with_min_len(MIN_PARALLEL_LEN)
            .enumerate()
            .for_each(|(r, out)| {
                let (lo, hi) = (offsets[r], offsets[r + 1]);
                *out = (lo..hi).map(|k| vals[k] * x[cols[k]]).sum();
            });
        Ok(y)
    }

    /// [`Mesh`] over the blocks' distinct **row** supports (the dual side:
    /// where a right-hand side is read and where `A · x` lands) — one POI1
    /// submesh per distinct support, **sharing the blocks' own handles**
    /// (nothing copied, first-seen order).
    ///
    /// The projection target for building a field that combines with this
    /// matrix's row-side fields: `restrict(&f_ext, &k.row_mesh()?)` lands the
    /// external forces on the very supports [`mul_field`](Self::mul_field)
    /// (internal forces `K·u`) lives on, so `&f_ext_r - &f_int` aligns zone by
    /// zone instead of passing through. Available before assembly (the
    /// supports are structural).
    ///
    /// ```
    /// # use pyrucast::models::symmetry::MaterialSymmetry;
    /// # use pyrucast::aggregate::Aggregate;
    /// # use pyrucast::atoms::{ElementType, Node};
    /// # use pyrucast::containers::finite_element_space::FiniteElementSpace;
    /// # use pyrucast::containers::matrix::Matrix;
    /// # use pyrucast::containers::mesh::{Mesh, SubMesh};
    /// # use pyrucast::containers::model::Model;
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # use pyrucast::ops::{element_field, matrix};
    /// # use pyrucast::ops::model;
    /// # let coords = Handle::new(Coords::new(1).unwrap());
    /// # let a = Node::create_in(coords.clone(), &[0.0]).unwrap();
    /// # let b = Node::create_in(coords.clone(), &[1.0]).unwrap();
    /// # let mut mesh = Mesh::from_submesh(SubMesh::new(coords, ElementType::SEG2));
    /// # mesh.add_cell(&[a.id(), b.id()]).unwrap();
    /// # let fes = FiniteElementSpace::lagrange1(&mesh).unwrap();
    /// # let model = model::heat_conduction(&fes, MaterialSymmetry::Isotropic).unwrap();
    /// # let materials = element_field::material_field(&model, &[("k", 1.0)]).unwrap();
    /// # let k = matrix::stiffness(&model, &materials).unwrap();
    /// // The **row** support: the projection target of a right-hand side.
    /// assert_eq!(k.row_mesh().unwrap().cell_count(), 2);
    /// ```
    pub fn row_mesh(&self) -> Result<Mesh> {
        self.support_mesh(true)
    }

    /// [`Mesh`] over the blocks' distinct **column** supports (the primal
    /// side: where a `solve` solution lives). Column twin of
    /// [`row_mesh`](Self::row_mesh) — e.g. to project an initial or imposed
    /// field onto the exact supports of the solution before combining.
    ///
    /// ```
    /// # use pyrucast::models::symmetry::MaterialSymmetry;
    /// # use pyrucast::aggregate::Aggregate;
    /// # use pyrucast::atoms::{ElementType, Node};
    /// # use pyrucast::containers::finite_element_space::FiniteElementSpace;
    /// # use pyrucast::containers::matrix::Matrix;
    /// # use pyrucast::containers::mesh::{Mesh, SubMesh};
    /// # use pyrucast::containers::model::Model;
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # use pyrucast::ops::{element_field, matrix};
    /// # use pyrucast::ops::model;
    /// # let coords = Handle::new(Coords::new(1).unwrap());
    /// # let a = Node::create_in(coords.clone(), &[0.0]).unwrap();
    /// # let b = Node::create_in(coords.clone(), &[1.0]).unwrap();
    /// # let mut mesh = Mesh::from_submesh(SubMesh::new(coords, ElementType::SEG2));
    /// # mesh.add_cell(&[a.id(), b.id()]).unwrap();
    /// # let fes = FiniteElementSpace::lagrange1(&mesh).unwrap();
    /// # let model = model::heat_conduction(&fes, MaterialSymmetry::Isotropic).unwrap();
    /// # let materials = element_field::material_field(&model, &[("k", 1.0)]).unwrap();
    /// # let k = matrix::stiffness(&model, &materials).unwrap();
    /// // The **column** support: that of a field being multiplied.
    /// assert_eq!(k.col_mesh().unwrap().cell_count(), 2);
    /// ```
    pub fn col_mesh(&self) -> Result<Mesh> {
        self.support_mesh(false)
    }

    /// A fresh [`Matrix`] holding only the blocks **whose nature set contains** the
    /// given [`Physics`] (`k.filter(Physics::Mechanical)` → every block that is at
    /// least mechanical). The matrix-side twin of
    /// [`Model::filter`](crate::containers::model::Model::filter).
    ///
    /// Block order is preserved and handles are **shared** (refcount bump) via
    /// [`Aggregate::subset`]. Blocks with an **empty** nature set (built outside
    /// assembly — nothing tags them) are never selected by a concrete nature; tag
    /// them [`Physics::Other`] to reach them with `filter(Physics::Other)`. The
    /// result is **not assembled** — like any matrix with freshly added blocks,
    /// call [`Matrix::assemble`] before handing it to a solver.
    ///
    /// ```
    /// # use pyrucast::models::symmetry::MaterialSymmetry;
    /// # use pyrucast::aggregate::Aggregate;
    /// # use pyrucast::atoms::{ElementType, Node};
    /// # use pyrucast::containers::finite_element_space::FiniteElementSpace;
    /// # use pyrucast::containers::matrix::Matrix;
    /// # use pyrucast::containers::mesh::{Mesh, SubMesh};
    /// # use pyrucast::containers::model::Model;
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # use pyrucast::ops::{element_field, matrix};
    /// # let coords = Handle::new(Coords::new(1).unwrap());
    /// # let a = Node::create_in(coords.clone(), &[0.0]).unwrap();
    /// # let b = Node::create_in(coords.clone(), &[1.0]).unwrap();
    /// # let mut mesh = Mesh::from_submesh(SubMesh::new(coords, ElementType::SEG2));
    /// # mesh.add_cell(&[a.id(), b.id()]).unwrap();
    /// # let fes = FiniteElementSpace::lagrange1(&mesh).unwrap();
    /// # let model = model::heat_conduction(&fes, MaterialSymmetry::Isotropic).unwrap();
    /// # let materials = element_field::material_field(&model, &[("k", 1.0)]).unwrap();
    /// # let k = matrix::stiffness(&model, &materials).unwrap();
    /// # use pyrucast::models::Physics;
    /// # use pyrucast::ops::model;
    /// // The result is **not** assembled: call `assemble` before solving.
    /// let thermique = k.filter(Physics::Thermal);
    /// assert_eq!(thermique.len(), 1);
    /// assert!(k.filter(Physics::Mechanical).is_empty());
    /// ```
    pub fn filter(&self, physics: Physics) -> Matrix {
        self.keep(|natures| natures.contains(&physics))
    }

    /// The complement of [`filter`](Self::filter): a fresh [`Matrix`] holding
    /// only the blocks **whose nature set does not contain** the given
    /// [`Physics`] — the matrix-side twin of
    /// [`Model::exclude`](crate::containers::model::Model::exclude). The two
    /// compose: a constraint's blocks carry the nature of the physics they pin,
    /// so `filter(Thermal).exclude(Constraint)` keeps the conduction blocks
    /// alone. Not assembled, like `filter`; an untagged block is never excluded.
    ///
    /// ```
    /// # use pyrucast::models::symmetry::MaterialSymmetry;
    /// # use pyrucast::aggregate::Aggregate;
    /// # use pyrucast::atoms::{ElementType, Node};
    /// # use pyrucast::containers::finite_element_space::FiniteElementSpace;
    /// # use pyrucast::containers::mesh::{Mesh, SubMesh};
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # use pyrucast::models::{Physics, RelationSense};
    /// # use pyrucast::ops::{element_field, matrix, mesh, model};
    /// # let coords = Handle::new(Coords::new(1).unwrap());
    /// # let a = Node::create_in(coords.clone(), &[0.0]).unwrap();
    /// # let b = Node::create_in(coords.clone(), &[1.0]).unwrap();
    /// # let mut sm = Mesh::from_submesh(SubMesh::new(coords, ElementType::SEG2));
    /// # sm.add_cell(&[a.id(), b.id()]).unwrap();
    /// # let fes = FiniteElementSpace::lagrange1(&sm).unwrap();
    /// # let clamp = mesh::poi1_from_nodes(&[a.clone()]).unwrap();
    /// let conduction = model::heat_conduction(&fes, MaterialSymmetry::Isotropic)?;
    /// let m = conduction.union(&model::dirichlet(&clamp, &conduction, "T", RelationSense::Equality)?)?;
    /// let materials = element_field::material_field(&m, &[("k", 1.0)])?;
    /// let k = matrix::stiffness(&m, &materials)?;
    /// // The conduction block plus the Dirichlet's C / Cᵀ pair, all thermal…
    /// assert_eq!(k.filter(Physics::Thermal).len(), 3);
    /// // …and the conduction block alone once the constraint is excluded.
    /// assert_eq!(k.filter(Physics::Thermal).exclude(Physics::Constraint).len(), 1);
    /// # Ok::<(), pyrucast::PyrucastError>(())
    /// ```
    pub fn exclude(&self, physics: Physics) -> Matrix {
        self.keep(|natures| !natures.contains(&physics))
    }

    /// The blocks whose nature set passes `keep`, handles shared.
    fn keep(&self, keep: impl Fn(&[Physics]) -> bool) -> Matrix {
        // Built block by block rather than through `subset`: that one is
        // fallible on an out-of-range index, which selecting by predicate
        // cannot produce — and `Matrix` is the one aggregate with no
        // `check_push`, so appending never fails either.
        let mut out = Matrix::empty();
        for h in self {
            if keep(h.read().physics()) {
                out.push(h.clone());
            }
        }
        out.post_push();
        out
    }

    /// The set of [`Physics`] natures present across this matrix's blocks —
    /// first-seen order, deduplicated. Empty if no block is tagged.
    /// A matrix aggregating several physics reports **several** tags here (e.g.
    /// a heat model with a Dirichlet → `[Thermal, Constraint]`).
    ///
    /// ```
    /// # use pyrucast::models::symmetry::MaterialSymmetry;
    /// # use pyrucast::aggregate::Aggregate;
    /// # use pyrucast::atoms::{ElementType, Node};
    /// # use pyrucast::containers::finite_element_space::FiniteElementSpace;
    /// # use pyrucast::containers::matrix::Matrix;
    /// # use pyrucast::containers::mesh::{Mesh, SubMesh};
    /// # use pyrucast::containers::model::Model;
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # use pyrucast::ops::{element_field, matrix};
    /// # let coords = Handle::new(Coords::new(1).unwrap());
    /// # let a = Node::create_in(coords.clone(), &[0.0]).unwrap();
    /// # let b = Node::create_in(coords.clone(), &[1.0]).unwrap();
    /// # let mut mesh = Mesh::from_submesh(SubMesh::new(coords, ElementType::SEG2));
    /// # mesh.add_cell(&[a.id(), b.id()]).unwrap();
    /// # let fes = FiniteElementSpace::lagrange1(&mesh).unwrap();
    /// # let model = model::heat_conduction(&fes, MaterialSymmetry::Isotropic).unwrap();
    /// # let materials = element_field::material_field(&model, &[("k", 1.0)]).unwrap();
    /// # let k = matrix::stiffness(&model, &materials).unwrap();
    /// # use pyrucast::models::Physics;
    /// # use pyrucast::ops::model;
    /// // The kinds **present**, deduplicated.
    /// assert!(k.physics().contains(&Physics::Thermal));
    /// ```
    pub fn physics(&self) -> Vec<Physics> {
        let mut out: Vec<Physics> = Vec::new();
        for h in self {
            for &p in h.read().physics() {
                if !out.contains(&p) {
                    out.push(p);
                }
            }
        }
        out
    }

    /// Shared body of `row_mesh` / `col_mesh`.
    fn support_mesh(&self, rows: bool) -> Result<Mesh> {
        let mut out = Mesh::empty();
        for h in self {
            let s = h.read();
            let sup = if rows {
                s.row_support.clone()
            } else {
                s.col_support.clone()
            };
            if !out.iter().any(|m| m.same_object(&sup)) {
                out.add_sub(sup)?;
            }
        }
        Ok(out)
    }

    /// Wrap a flat **column-ordered** vector (`assembled.col_dofs` order — the
    /// layout a solver's solution comes in) into a [`NodeField`] whose zones
    /// **share the blocks' `col_support` handles**: one zone per distinct
    /// column support, carrying the union of the primal variables the blocks
    /// declare on it. No support `SubMesh` is materialised — the zones sit on
    /// the very POI1 supports the sub-models built once at construction, so
    /// the output satisfies [`same_support`](crate::containers::field::SubField::same_support)
    /// with any other field on those supports, across solves and re-assemblies.
    ///
    /// A `(node, variable)` pair a support carries but the DOF table does not
    /// reads as `0.0` (the [`NodeField::gather`] convention). Interface nodes
    /// shared by several supports are stored once per zone, with equal values
    /// by construction (they come from the same vector).
    ///
    /// Requires an assembled matrix.
    ///
    /// ```
    /// # use pyrucast::aggregate::Aggregate;
    /// # use pyrucast::atoms::{ElementType, Node};
    /// # use pyrucast::containers::matrix::{DofOrdering, Matrix, SubMatrix, Symmetry};
    /// # use pyrucast::containers::mesh::SubMesh;
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # let coords = Handle::new(Coords::new(1).unwrap());
    /// # let a = Node::create_in(coords.clone(), &[0.0]).unwrap();
    /// # let b = Node::create_in(coords.clone(), &[1.0]).unwrap();
    /// # let support = {
    /// #     let mut sm = SubMesh::new(coords.clone(), ElementType::POI1);
    /// #     sm.add_cell(&[a.id()]).unwrap();
    /// #     sm.add_cell(&[b.id()]).unwrap();
    /// #     Handle::new(sm)
    /// # };
    /// # let bloc = || {
    /// #     let mut z = SubMatrix::new(
    /// #         support.clone(), support.clone(), vec!["q".into()], vec!["T".into()],
    /// #         DofOrdering::NodesThenVars, Symmetry::Full).unwrap();
    /// #     z.add_entry(a.id(), "q", a.id(), "T", 2.0).unwrap();
    /// #     z.add_entry(a.id(), "q", b.id(), "T", -1.0).unwrap();
    /// #     z.add_entry(b.id(), "q", a.id(), "T", -1.0).unwrap();
    /// #     z.add_entry(b.id(), "q", b.id(), "T", 2.0).unwrap();
    /// #     z
    /// # };
    /// # use pyrucast::containers::field::SubField;
    /// let mut k = Matrix::empty();
    /// k.add_sub(Handle::new(bloc()))?;
    /// k.assemble()?;
    /// // A flat vector, in column DOF order, becomes a field again —
    /// // laid on the **existing** POI1 supports, materializing no other.
    /// let f = k.field_from_col_values(&[10.0, 20.0])?;
    /// assert_eq!(f.get(0)?.read().value(b.id(), "T")?, 20.0);
    /// # Ok::<(), pyrucast::PyrucastError>(())
    /// ```
    pub fn field_from_col_values(&self, x: &[f64]) -> Result<NodeField> {
        self.field_from_flat_values(x, false)
    }

    /// Row-side twin of [`field_from_col_values`](Self::field_from_col_values):
    /// wrap a flat **row-ordered** vector (`assembled.row_dofs` order — the
    /// layout `A · x` comes in) into a [`NodeField`] whose zones share the
    /// blocks' `row_support` handles and carry their dual variables.
    ///
    /// ```
    /// # use pyrucast::aggregate::Aggregate;
    /// # use pyrucast::atoms::{ElementType, Node};
    /// # use pyrucast::containers::matrix::{DofOrdering, Matrix, SubMatrix, Symmetry};
    /// # use pyrucast::containers::mesh::SubMesh;
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # let coords = Handle::new(Coords::new(1).unwrap());
    /// # let a = Node::create_in(coords.clone(), &[0.0]).unwrap();
    /// # let b = Node::create_in(coords.clone(), &[1.0]).unwrap();
    /// # let support = {
    /// #     let mut sm = SubMesh::new(coords.clone(), ElementType::POI1);
    /// #     sm.add_cell(&[a.id()]).unwrap();
    /// #     sm.add_cell(&[b.id()]).unwrap();
    /// #     Handle::new(sm)
    /// # };
    /// # let bloc = || {
    /// #     let mut z = SubMatrix::new(
    /// #         support.clone(), support.clone(), vec!["q".into()], vec!["T".into()],
    /// #         DofOrdering::NodesThenVars, Symmetry::Full).unwrap();
    /// #     z.add_entry(a.id(), "q", a.id(), "T", 2.0).unwrap();
    /// #     z.add_entry(a.id(), "q", b.id(), "T", -1.0).unwrap();
    /// #     z.add_entry(b.id(), "q", a.id(), "T", -1.0).unwrap();
    /// #     z.add_entry(b.id(), "q", b.id(), "T", 2.0).unwrap();
    /// #     z
    /// # };
    /// # use pyrucast::containers::field::SubField;
    /// let mut k = Matrix::empty();
    /// k.add_sub(Handle::new(bloc()))?;
    /// k.assemble()?;
    /// // Its twin for the rows: the layout `A · x` comes in,
    /// // and whose components are the **dual** variables.
    /// let f = k.field_from_row_values(&[1.0, 2.0])?;
    /// assert_eq!(f.get(0)?.read().value(b.id(), "q")?, 2.0);
    /// # Ok::<(), pyrucast::PyrucastError>(())
    /// ```
    pub fn field_from_row_values(&self, y: &[f64]) -> Result<NodeField> {
        self.field_from_flat_values(y, true)
    }

    /// Shared body of `field_from_{col,row}_values` (`rows` picks the side).
    fn field_from_flat_values(&self, values: &[f64], rows: bool) -> Result<NodeField> {
        let a = self.assembled_or_err()?;
        let keys = if rows { &a.row_keys } else { &a.col_keys };
        if values.len() != keys.len() {
            return Err(PyrucastError::Message(format!(
                "field_from_{}_values: {} value(s) for {} DOF(s)",
                if rows { "row" } else { "col" },
                values.len(),
                keys.len()
            )));
        }
        // Global DOF key → flat index, one hash pass over eight-byte keys.
        let index: HashMap<DofKey, usize> = keys.iter().enumerate().map(|(i, &k)| (k, i)).collect();
        let slot_of: HashMap<&str, u32> = a
            .vars
            .iter()
            .enumerate()
            .map(|(i, v)| (v.as_str(), i as u32))
            .collect();

        // Group the blocks by support slot; union their variables per group.
        // Same slot ⇒ same sealed POI1 ⇒ same node list, read from the support.
        struct Group {
            support: Handle<SubMesh>,
            vars: Vec<String>,
        }
        let mut groups: Vec<Group> = Vec::new();
        for h in self {
            let s = h.read();
            let (support, vars) = if rows {
                (s.row_support().clone(), s.dual_vars())
            } else {
                (s.col_support().clone(), s.primal_vars())
            };
            match groups.iter_mut().find(|g| g.support.same_object(&support)) {
                Some(g) => {
                    for v in vars {
                        if !g.vars.contains(v) {
                            g.vars.push(v.clone());
                        }
                    }
                }
                None => groups.push(Group {
                    support,
                    vars: vars.to_vec(),
                }),
            }
        }

        // One zone per group, on the block's own support handle. The field's
        // row order is the support's cell order, which is the very connectivity
        // read below, so values are written positionally, no per-node lookup.
        let mut out = NodeField::default();
        for g in &groups {
            use crate::containers::field::SubField;
            // Before the guard: `from_poi1` seals, which reads this same handle.
            let mut sub = SubNodeField::from_poi1(&g.support, g.vars.clone())?;
            let ncomp = g.vars.len();
            let vals = sub.values_mut();
            // The variables are resolved to slots once per zone, never per node.
            let slots: Vec<Option<u32>> = g
                .vars
                .iter()
                .map(|v| slot_of.get(v.as_str()).copied())
                .collect();
            let support = g.support.read();
            for (ni, nid) in support.connectivity().iter().enumerate() {
                for (ci, slot) in slots.iter().enumerate() {
                    let Some(slot) = slot else { continue };
                    if let Some(&gi) = index.get(&dof_key(*nid, *slot)) {
                        vals[ni * ncomp + ci] = values[gi];
                    }
                }
            }
            drop(support);
            out.add_sub(Handle::new(sub))?;
        }
        Ok(out)
    }

    /// `y = A · x` against a [`NodeField`]. The column vector `x` is read from
    /// `x_field` at the matrix's **column** DOFs (aggregate resolution, first
    /// zone wins; a DOF no zone defines reads as `0.0`); the result `y` is a
    /// `NodeField` whose zones **share the blocks' row supports**
    /// ([`field_from_row_values`](Self::field_from_row_values)) and carry
    /// their dual variables.
    ///
    /// Columns carry the **primal** variables and rows the **dual** ones
    /// (`K · u = f`), so this maps a *primal* field (e.g. `"T"`, `"u"`) to a
    /// *dual* one (e.g. `"q"`). That is the exact mirror of
    /// [`crate::ops::solver::solve`], which reads a *dual* right-hand side at the
    /// rows and produces a *primal* solution at the columns. Both use
    /// [`NodeField::gather`] / [`NodeField::from_dof_values`] to bridge the
    /// abstract field and the flat DOF vector. Requires an assembled matrix,
    /// unless it has no block at all: an empty matrix gives an empty field,
    /// zero everywhere. The `*` operator (`&matrix * &field`) is sugar for
    /// this method.
    ///
    /// **Errors**: `x_field` on another `Coords` than the matrix's — a node
    /// number only means something inside one `Coords`, and the column DOFs
    /// are node numbers (« mismatched Coords »). An empty `x_field` defines
    /// no node number: it reads zero, as a DOF no zone defines does.
    ///
    /// ```
    /// # use pyrucast::aggregate::Aggregate;
    /// # use pyrucast::atoms::{ElementType, Node};
    /// # use pyrucast::containers::matrix::{DofOrdering, Matrix, SubMatrix, Symmetry};
    /// # use pyrucast::containers::mesh::SubMesh;
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # let coords = Handle::new(Coords::new(1).unwrap());
    /// # let a = Node::create_in(coords.clone(), &[0.0]).unwrap();
    /// # let b = Node::create_in(coords.clone(), &[1.0]).unwrap();
    /// # let support = {
    /// #     let mut sm = SubMesh::new(coords.clone(), ElementType::POI1);
    /// #     sm.add_cell(&[a.id()]).unwrap();
    /// #     sm.add_cell(&[b.id()]).unwrap();
    /// #     Handle::new(sm)
    /// # };
    /// # let bloc = || {
    /// #     let mut z = SubMatrix::new(
    /// #         support.clone(), support.clone(), vec!["q".into()], vec!["T".into()],
    /// #         DofOrdering::NodesThenVars, Symmetry::Full).unwrap();
    /// #     z.add_entry(a.id(), "q", a.id(), "T", 2.0).unwrap();
    /// #     z.add_entry(a.id(), "q", b.id(), "T", -1.0).unwrap();
    /// #     z.add_entry(b.id(), "q", a.id(), "T", -1.0).unwrap();
    /// #     z.add_entry(b.id(), "q", b.id(), "T", 2.0).unwrap();
    /// #     z
    /// # };
    /// # use pyrucast::containers::field::SubField;
    /// # use pyrucast::containers::node_field::NodeField;
    /// let mut k = Matrix::empty();
    /// k.add_sub(Handle::new(bloc()))?;
    /// k.assemble()?;
    /// // `x` is read at the **column** DOFs (primal), the result lives on the
    /// // **Row** DOFs (dual): K · u = f. The `*` operator is its sugar.
    /// let x = NodeField::from_submesh(&k.col_mesh()?.get(0)?, vec!["T".into()])?;
    /// x.get(0)?.write().set_uniform("T", 1.0)?;
    /// let y = k.mul_field(&x)?;
    /// // This block's rows sum to 1, hence K · 1 = 1.
    /// assert_eq!(y.get(0)?.read().value(a.id(), "q")?, 1.0);
    /// // A matrix without any block: nothing, zero everywhere.
    /// assert!(Matrix::empty().mul_field(&x)?.is_empty());
    /// // A field on another `Coords` shares no node number: refused.
    /// # let other = Handle::new(Coords::new(1).unwrap());
    /// # let p = Node::create_in(other.clone(), &[0.0])?;
    /// # let sm_b = { let mut s = SubMesh::new(other, ElementType::POI1); s.add_cell(&[p.id()])?; Handle::new(s) };
    /// let x_b = NodeField::from_submesh(&sm_b, vec!["T".into()])?;
    /// assert!(k.mul_field(&x_b).is_err());
    /// # Ok::<(), pyrucast::PyrucastError>(())
    /// ```
    pub fn mul_field(&self, x_field: &NodeField) -> Result<NodeField> {
        if self.is_empty() {
            return Ok(NodeField::default());
        }
        // A node number only means something inside one `Coords`: the column
        // DOFs are the matrix's, and the field must stand on them. An empty
        // field defines no node number and reads zero, as everywhere.
        if !x_field.is_empty() {
            if let Some(coords) = self.iter().next().map(|h| h.read().coords()) {
                crate::coords::ensure_same_coords(&coords, &x_field.coords()?)?;
            }
        }
        let x = x_field.gather(&self.col_dofs()?);
        let y = self.mul_values(&x)?;
        self.field_from_row_values(&y)
    }

    /// A fresh [`Matrix`] with every block replaced by `f(block.clone())`, each
    /// re-inserted under a **new handle**. Never mutates `self` or any of its
    /// blocks in place: `add_sub`/`union`/`filter` share `Handle<SubMatrix>`s
    /// (same handle, refcount bump), so mutating
    /// one would silently reach every other `Matrix` aliasing it. Like
    /// [`filter`](Self::filter), the result is **not assembled**.
    fn map_blocks(&self, f: impl Fn(SubMatrix) -> SubMatrix) -> Matrix {
        let mut out = Matrix::empty();
        for h in self {
            let mapped = f((*h.read()).clone());
            out.push(Handle::new(mapped));
        }
        out.post_push();
        out
    }

    /// A fresh [`Matrix`] whose values are `self`'s put through `f` — the engine
    /// behind `Mul<f64>`, `Div<f64>` and `Neg`, which pass `|v| v * s`,
    /// `|v| v / s` and `|v| -v`.
    ///
    /// `f` lands on each block's [`factor`](SubMatrix::factor), never on the
    /// stored `coo`, so a computed block scales exactly like a literal one.
    ///
    /// **The assembled CSR comes along, scaled.** Scaling every block by the
    /// same amount scales every entry by it, leaving the sparsity untouched, so
    /// the assembly stays valid: only `values` is walked. Dropping it instead —
    /// as this did until the operators were reworked — meant the mandatory
    /// `assemble()` re-ran every element kernel over the whole mesh to apply one
    /// scalar. The index arrays and the name table are `Arc`s and are shared
    /// rather than copied ([`AssembledCsr`]). Note that `(Σ v) · s` is not, bit
    /// for bit, the `Σ (v · s)` a re-assembly would compute: both are the same
    /// quantity to within rounding, each reproducible.
    ///
    /// The cached factorization is *not* carried over: the fresh `Matrix` starts
    /// without one.
    fn scaled(&self, f: impl Fn(f64) -> f64) -> Matrix {
        let mut out = self.map_blocks(|mut b| {
            b.factor = f(b.factor);
            b
        });
        // After `map_blocks`, whose `post_push` has just cleared this.
        out.assembled = self.assembled.as_ref().map(|a| AssembledData {
            vars: a.vars.clone(),
            row_keys: a.row_keys.clone(),
            col_keys: a.col_keys.clone(),
            csr: AssembledCsr {
                row_offsets: a.csr.row_offsets.clone(),
                col_indices: a.csr.col_indices.clone(),
                values: a.csr.values.iter().map(|&v| f(v)).collect(),
                ncols: a.csr.ncols,
            },
        });
        out
    }

    /// [`scaled`](Self::scaled) for an owner: same result, but a block **no one
    /// else holds** is rescaled where it lies instead of being copied.
    ///
    /// A block is rebuilt only to protect the other matrices sharing it. When
    /// [`Handle::is_sole_owner`] says there are none — the common case for a
    /// matrix just back from [`crate::ops::matrix::stiffness`] — there is nobody
    /// to protect, and a literal block's COO need not be copied at all.
    fn scale_in_place(&mut self, f: impl Fn(f64) -> f64) {
        for h in self.items_mut() {
            if h.is_sole_owner() {
                let mut blk = h.write();
                blk.factor = f(blk.factor);
            } else {
                let mut blk = (*h.read()).clone();
                blk.factor = f(blk.factor);
                *h = Handle::new(blk);
            }
        }
        if let Some(a) = &mut self.assembled {
            for v in &mut a.csr.values {
                *v = f(*v);
            }
        }
        // Scaled values ⇒ any factorization of the old ones is stale. Done by
        // hand: nothing was pushed, so `post_push` never ran.
        *self.factorization.get_mut() = None;
    }

    /// `self + other`: the values each operand was assembled with, added over
    /// the union of their DOFs, and the blocks of both, **shared** and
    /// deliberately **not** deduplicated, to describe the result — the engine
    /// behind `Add`/`Sub`.
    ///
    /// Nothing is evaluated again. A matrix is assembled once, on the
    /// configuration active at that moment; a sum adds those values, whatever
    /// configuration is active when it is taken. So a matrix assembled on the
    /// reference and one assembled on the deformed shape add as they are.
    ///
    /// This is what parts `+` from `|`: [`Aggregate::union`] drops a block whose
    /// slot it already holds, so `k | k` is `k`, whereas a sum counts a
    /// contribution as many times as it is handed over — `k + k` is `2k`.
    ///
    /// **Errors**: an operand that carries a computed block and was never
    /// assembled — its values do not exist yet. An operand of written blocks
    /// only is assembled on the way. Two operands on two `Coords` are refused
    /// (« mismatched Coords »): a node number only means something inside one,
    /// and a sum would read the second operand's values under the first's
    /// numbering.
    fn added(&self, other: &Matrix) -> Result<Matrix> {
        let (own_a, own_b);
        let a = match &self.assembled {
            Some(a) => a,
            None => {
                own_a = self.literal_values()?;
                &own_a
            }
        };
        let b = match &other.assembled {
            Some(b) => b,
            None => {
                own_b = other.literal_values()?;
                &own_b
            }
        };
        let mut out = Matrix::empty();
        for h in self.iter().chain(other.iter()) {
            // `add_sub`, not `push`: its `check_push` refuses a block on
            // another `Coords` than the first one's — the sum of two bars
            // would otherwise read one body's values under the other's node
            // numbers, and panic once a permutation sorts them.
            out.add_sub(h.clone())?;
        }
        let coords = out.iter().next().map(|h| h.read().coords());
        let coords = coords.as_ref().map(|c| c.read());
        let perm = coords.as_ref().and_then(|c| c.permutation());
        let values = a.sum(b, perm, out.symmetric());
        drop(coords);
        out.set_values(values);
        Ok(out)
    }

    /// The values of an unassembled operand of a sum, which only literal blocks
    /// hold.
    fn literal_values(&self) -> Result<AssembledData> {
        if self.iter().any(|h| h.read().is_computed()) {
            return Err(PyrucastError::Message(
                "matrix sum: an operand carries a computed block that was never \
                 assembled, so its values do not exist yet; assemble it first \
                 (m.assemble()), on the configuration it belongs to"
                    .into(),
            ));
        }
        let mut literal = Matrix::empty();
        for h in self {
            literal.push(h.clone());
        }
        literal.post_push();
        literal.assemble_written()?;
        Ok(literal
            .assembled
            .take()
            .expect("assemble_written assembles"))
    }
}

impl std::ops::Mul<&NodeField> for &Matrix {
    type Output = Result<NodeField>;
    /// `&matrix * &field` — sugar for [`Matrix::mul_field`]. Fallible (the
    /// matrix must be assembled), so the result is a `Result`: `(&k * &x)?`.
    fn mul(self, rhs: &NodeField) -> Self::Output {
        self.mul_field(rhs)
    }
}

impl std::ops::Mul<&NodeField> for Matrix {
    type Output = Result<NodeField>;
    fn mul(self, rhs: &NodeField) -> Self::Output {
        self.mul_field(rhs)
    }
}

// ─── Matrix scalar operators ────────────────────────────────────────────────
//
// `&matrix * s`, `/ s` and `-matrix` — a fresh `Matrix` whose blocks are scaled
// clones of `self`'s, carrying the assembled CSR along, scaled (see `scaled`).
// The owning forms rescale in place whatever block no one else holds
// (`scale_in_place`). **Infallible**: the clones come from one matrix, hence
// from one `Coords`, so `check_push` has nothing to refuse — except a
// division, which refuses a divisor no matrix can survive (`check_divisor`).

impl std::ops::Mul<f64> for &Matrix {
    type Output = Matrix;
    fn mul(self, rhs: f64) -> Self::Output {
        self.scaled(|v| v * rhs)
    }
}

impl std::ops::Mul<f64> for Matrix {
    type Output = Matrix;
    fn mul(mut self, rhs: f64) -> Self::Output {
        self.scale_in_place(|v| v * rhs);
        self
    }
}

// Scalar on the left — `2.0 * k` reads as the mathematics does.
impl std::ops::Mul<Matrix> for f64 {
    type Output = Matrix;
    fn mul(self, rhs: Matrix) -> Matrix {
        rhs * self
    }
}

impl std::ops::Mul<&Matrix> for f64 {
    type Output = Matrix;
    fn mul(self, rhs: &Matrix) -> Matrix {
        rhs * self
    }
}

impl std::ops::Div<f64> for &Matrix {
    type Output = Matrix;
    #[track_caller]
    fn div(self, rhs: f64) -> Self::Output {
        let d = check_divisor(rhs);
        self.scaled(|v| v / d)
    }
}

impl std::ops::Div<f64> for Matrix {
    type Output = Matrix;
    #[track_caller]
    fn div(mut self, rhs: f64) -> Self::Output {
        let d = check_divisor(rhs);
        self.scale_in_place(|v| v / d);
        self
    }
}

impl std::ops::Neg for &Matrix {
    type Output = Matrix;
    fn neg(self) -> Matrix {
        self.scaled(|v| -v)
    }
}

impl std::ops::Neg for Matrix {
    type Output = Matrix;
    fn neg(mut self) -> Matrix {
        self.scale_in_place(|v| -v);
        self
    }
}

// ─── Matrix algebra: `a + b`, `a - b` ───────────────────────────────────────
//
// A sum adds **values**: each operand as it was assembled, on the configuration
// active at that moment, added over the union of their DOFs. The result is
// assembled and ready to solve; its blocks, both operands', shared and not
// deduplicated, describe it. Nothing is evaluated again, so a matrix built on
// the reference and one built on the deformed shape add as they are.
//
// This is where `+` parts from `|`. `union` drops a block it already holds, so
// `k | k` is `k` — a set of blocks, not assembled, that `assemble()` evaluates
// on the configuration active then. A sum counts a contribution once per
// handing over: `k + k` is `2k`.
//
// **Fallible**: an operand that carries a computed block and was never
// assembled has no values to add (`(&a + &b)?`). `a - b` adds `-b`, which
// scales `b`'s values and copies its blocks (the factor lives in the block).

impl SubMatrix {
    /// This block alone in a fresh one-block [`Matrix`], copied into a new
    /// handle — the operand the mixed block/matrix sums are built from.
    fn as_matrix(&self) -> Matrix {
        self.clone().into_matrix()
    }

    /// This block alone in a fresh one-block [`Matrix`], under a new handle.
    /// Cannot fail: an empty matrix accepts any block.
    pub(crate) fn into_matrix(self) -> Matrix {
        let mut out = Matrix::empty();
        out.push(Handle::new(self));
        out.post_push();
        out
    }

    /// This block negated, alone in a fresh [`Matrix`] — the right-hand side of
    /// a subtraction.
    fn as_negated_matrix(&self) -> Matrix {
        (-self).as_matrix()
    }
}

/// Write the three owned/borrowed variants of a binary operator whose reference
/// form (`&lhs op &rhs`) is already spelled out just above.
macro_rules! forward_ref_binop {
    ($trait:ident, $method:ident, $lhs:ty, $rhs:ty) => {
        impl std::ops::$trait<$rhs> for &$lhs {
            type Output = Result<Matrix>;
            fn $method(self, rhs: $rhs) -> Result<Matrix> {
                std::ops::$trait::$method(self, &rhs)
            }
        }
        impl std::ops::$trait<&$rhs> for $lhs {
            type Output = Result<Matrix>;
            fn $method(self, rhs: &$rhs) -> Result<Matrix> {
                std::ops::$trait::$method(&self, rhs)
            }
        }
        impl std::ops::$trait<$rhs> for $lhs {
            type Output = Result<Matrix>;
            fn $method(self, rhs: $rhs) -> Result<Matrix> {
                std::ops::$trait::$method(&self, &rhs)
            }
        }
    };
}

impl std::ops::Add<&Matrix> for &Matrix {
    type Output = Result<Matrix>;
    fn add(self, rhs: &Matrix) -> Result<Matrix> {
        self.added(rhs)
    }
}

impl std::ops::Sub<&Matrix> for &Matrix {
    type Output = Result<Matrix>;
    fn sub(self, rhs: &Matrix) -> Result<Matrix> {
        self.added(&-rhs)
    }
}

impl std::ops::Add<&SubMatrix> for &Matrix {
    type Output = Result<Matrix>;
    fn add(self, rhs: &SubMatrix) -> Result<Matrix> {
        self.added(&rhs.as_matrix())
    }
}

impl std::ops::Sub<&SubMatrix> for &Matrix {
    type Output = Result<Matrix>;
    fn sub(self, rhs: &SubMatrix) -> Result<Matrix> {
        self.added(&rhs.as_negated_matrix())
    }
}

impl std::ops::Add<&Matrix> for &SubMatrix {
    type Output = Result<Matrix>;
    fn add(self, rhs: &Matrix) -> Result<Matrix> {
        self.as_matrix().added(rhs)
    }
}

impl std::ops::Sub<&Matrix> for &SubMatrix {
    type Output = Result<Matrix>;
    fn sub(self, rhs: &Matrix) -> Result<Matrix> {
        self.as_matrix().added(&-rhs)
    }
}

impl std::ops::Add<&SubMatrix> for &SubMatrix {
    type Output = Result<Matrix>;
    fn add(self, rhs: &SubMatrix) -> Result<Matrix> {
        self.as_matrix().added(&rhs.as_matrix())
    }
}

impl std::ops::Sub<&SubMatrix> for &SubMatrix {
    type Output = Result<Matrix>;
    fn sub(self, rhs: &SubMatrix) -> Result<Matrix> {
        self.as_matrix().added(&rhs.as_negated_matrix())
    }
}

forward_ref_binop!(Add, add, Matrix, Matrix);
forward_ref_binop!(Sub, sub, Matrix, Matrix);
forward_ref_binop!(Add, add, Matrix, SubMatrix);
forward_ref_binop!(Sub, sub, Matrix, SubMatrix);
forward_ref_binop!(Add, add, SubMatrix, Matrix);
forward_ref_binop!(Sub, sub, SubMatrix, Matrix);
forward_ref_binop!(Add, add, SubMatrix, SubMatrix);
forward_ref_binop!(Sub, sub, SubMatrix, SubMatrix);

impl crate::dump::Dump for Matrix {
    fn render(&self, opts: &crate::dump::DumpOptions) -> String {
        // Build the global labelled grid on the fly — `collect_*_dofs` and
        // `build_global_triplets` take `&self`, so no assembly (which needs
        // `&mut`) is required: a matrix dumps the same content whether assembled
        // or not.
        let grid = (|| -> Result<String> {
            // When assembled, dump the cached CSR (the single source of truth —
            // and the only correct view for a matrix with *computed* blocks,
            // whose values the literal triplet path does not carry). Otherwise
            // build the labelled grid on the fly from the literal blocks.
            let (row_dofs, col_dofs, data) = if let Some(a) = &self.assembled {
                let nc = a.col_keys.len();
                let mut data = vec![0.0f64; a.row_keys.len() * nc];
                for (r, c, v) in a.csr.triplets() {
                    data[r * nc + c] = v;
                }
                (
                    Self::name_dofs(&a.row_keys, &a.vars),
                    Self::name_dofs(&a.col_keys, &a.vars),
                    data,
                )
            } else {
                let vars = self.field_names();
                let (row_keys, col_keys) = self.dof_orders(&vars)?;
                let triplets = self.build_global_triplets(&vars, &row_keys, &col_keys);
                let row_dofs = Self::name_dofs(&row_keys, &vars);
                let col_dofs = Self::name_dofs(&col_keys, &vars);
                let nc = col_dofs.len();
                let mut data = vec![0.0f64; row_dofs.len() * nc];
                for (r, c, v) in triplets {
                    data[r * nc + c] += v;
                }
                (row_dofs, col_dofs, data)
            };
            let row_labels: Vec<String> = row_dofs.iter().map(dof_label).collect();
            let col_labels: Vec<String> = col_dofs.iter().map(dof_label).collect();
            Ok(crate::dump::labeled_grid(
                &row_labels,
                &col_labels,
                &data,
                opts,
            ))
        })();
        match grid {
            Ok(g) => format!("{self}\n{g}"),
            Err(e) => format!("{self}\n<{e}>"),
        }
    }
}

// ─── Unit tests ────────────────────────────────────────────────────────────

// ─── Archive ────────────────────────────────────────────────────────────────

impl crate::archive::Archivable for SubMatrix {
    const TAG: &'static str = "SubMatrix";
    // No `on_load`: the block keeps no node list of its own — it reads its
    // supports, which the archive restores with it.
}

impl crate::archive::Archivable for Matrix {
    const TAG: &'static str = "Matrix";
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::aggregate::Aggregate;
    use crate::atoms::ElementType;
    use crate::atoms::Node;
    use crate::coords::Coords;
    use crate::handle::Handle;

    /// Build a POI1 SubMesh with `n` fresh nodes in a new 1-D Coords.
    /// Returns `(coords, nodes, support_handle)`.
    fn make_poi1(n: usize) -> (Handle<Coords>, Vec<Node>, Handle<SubMesh>) {
        let coords = Handle::new(Coords::new(1).unwrap());
        let nodes: Vec<Node> = (0..n)
            .map(|i| Node::create_in(coords.clone(), &[i as f64]).unwrap())
            .collect();
        let mut sm = SubMesh::new(coords.clone(), ElementType::POI1);
        for node in &nodes {
            sm.add_cell(&[node.id()]).unwrap();
        }
        (coords, nodes, Handle::new(sm))
    }

    /// Build a POI1 SubMesh whose connectivity **repeats** its first node:
    /// cells are `[a, b, a, c, …]`. Returns `(coords, nodes, support_handle)`,
    /// where `nodes` holds the distinct nodes in first-appearance order.
    fn make_poi1_repeated(n: usize) -> (Handle<Coords>, Vec<Node>, Handle<SubMesh>) {
        let coords = Handle::new(Coords::new(1).unwrap());
        let nodes: Vec<Node> = (0..n)
            .map(|i| Node::create_in(coords.clone(), &[i as f64]).unwrap())
            .collect();
        let mut sm = SubMesh::new(coords.clone(), ElementType::POI1);
        sm.add_cell(&[nodes[0].id()]).unwrap();
        for node in &nodes[1..] {
            sm.add_cell(&[node.id()]).unwrap();
            sm.add_cell(&[nodes[0].id()]).unwrap();
        }
        (coords, nodes, Handle::new(sm))
    }

    /// Why a block's support must have **distinct** nodes.
    ///
    /// The block reads its numbering straight from the support: row `i` is
    /// `(connectivity()[node_local], dual_vars[var])`, and `add_entry` / `get`
    /// find `node_local` through [`SubMesh::node_index`]. The two only agree
    /// when no node repeats — `node_index` stores a **dedup-compacted rank**,
    /// the connectivity a **flat position**.
    ///
    /// Every support in practice comes from `to_poi1`, which deduplicates, so
    /// the two coincide. This test pins both halves; the constructors refuse
    /// the second (see the test below).
    #[test]
    fn node_index_is_the_flat_position_only_on_a_deduplicated_support() {
        // Distinct nodes: rank and position coincide, for every node.
        let (_c, nodes, sup) = make_poi1(4);
        let guard = sup.read();
        for (position, nid) in guard.connectivity().iter().enumerate() {
            assert_eq!(
                guard.node_index()[nid],
                position,
                "deduplicated support: rank and position must agree on {nid:?}"
            );
        }
        assert_eq!(guard.node_index().len(), nodes.len());
        drop(guard);

        // Repeated node: they part company, and the gap is not benign — the
        // compacted rank names a row the flat position does not own.
        let (_c2, nodes2, sup2) = make_poi1_repeated(3);
        let guard2 = sup2.read();
        // Connectivity is [a, b, a, c, a]: `b` agrees at 1, `c` does not —
        // position 3 in the connectivity, rank 2 once deduplicated.
        assert_eq!(guard2.connectivity().len(), 5);
        assert_eq!(guard2.node_index()[&nodes2[1].id()], 1);
        assert_eq!(guard2.connectivity()[3], nodes2[2].id());
        assert_eq!(guard2.node_index()[&nodes2[2].id()], 2);
    }

    /// The constructors refuse a support that lists a node twice, or that is
    /// not a POI1, as a node field does: the block would number its rows by
    /// cell position and find them by distinct rank.
    #[test]
    fn a_block_refuses_a_support_that_repeats_a_node() {
        let vars = || (vec!["q".to_string()], vec!["T".to_string()]);
        let (_c, _nodes, repeated) = make_poi1_repeated(3);
        let (_c2, _nodes2, distinct) = make_poi1(2);
        for (rows, cols) in [(&repeated, &distinct), (&distinct, &repeated)] {
            let (d, p) = vars();
            let err = SubMatrix::new(
                rows.clone(),
                cols.clone(),
                d,
                p,
                DofOrdering::NodesThenVars,
                Symmetry::None,
            )
            .unwrap_err()
            .to_string();
            assert!(err.contains("distinct node"), "{err}");
        }

        let (c, nodes, _) = make_poi1(2);
        let mut seg = SubMesh::new(c, ElementType::SEG2);
        seg.add_cell(&[nodes[0].id(), nodes[1].id()]).unwrap();
        let seg = Handle::new(seg);
        let (d, p) = vars();
        let err = SubMatrix::new(
            seg.clone(),
            seg,
            d,
            p,
            DofOrdering::NodesThenVars,
            Symmetry::None,
        )
        .unwrap_err()
        .to_string();
        assert!(err.contains("requires a POI1"), "{err}");
    }

    // ── SubMatrix tests ─────────────────────────────────────────────────────

    #[test]
    fn empty_sub_matrix() {
        let (_cfg, _nodes, sup) = make_poi1(2);
        let m = SubMatrix::new(
            sup.clone(),
            sup,
            vec!["q".into()],
            vec!["T".into()],
            DofOrdering::NodesThenVars,
            Symmetry::None,
        )
        .unwrap();
        assert_eq!(m.n_rows(), 2);
        assert_eq!(m.n_cols(), 2);
        assert_eq!(m.entry_count(), 0);
        assert!(!m.is_symmetric());
    }

    /// The declared share survives a save and a reload — deserialization being
    /// the fourth way a block enters the world, alongside the three
    /// constructors. A `Half` that lost its identity on the way back would
    /// silently stop pairing, and nothing would say so.
    ///
    /// The value alone is round-tripped, not a whole block: a `SubMatrix` holds
    /// `Handle`s, which refuse to serialize outside an archive.
    #[test]
    fn symmetry_round_trips_through_serde() {
        let (left, right) = mint_pair(0x1234_5678_9abc_def0);
        for declared in [Symmetry::Full, Symmetry::None, Symmetry::Half(left)] {
            let bytes =
                bincode::serde::encode_to_vec(declared, bincode::config::standard()).unwrap();
            let (back, _): (Symmetry, usize) =
                bincode::serde::decode_from_slice(&bytes, bincode::config::standard()).unwrap();
            assert_eq!(back, declared, "{declared:?} did not survive");
        }
        assert_ne!(left, right);
    }

    /// The two identities of a pair differ, and only in the bit that says so.
    /// Two contents that differ give two pairs that differ.
    #[test]
    fn mint_pair_splits_one_content_in_two() {
        let (a, b) = mint_pair(0xdead_beef_0000_1111);
        assert_ne!(a, b);
        assert_eq!(a & !1, b & !1, "both halves name the same pair");
        assert_eq!(a & 1, 0);
        assert_eq!(b & 1, 1);
        // Minting is a function of the content alone — the same content reminted
        // gives the same pair, which is what lets an archive be reproducible.
        assert_eq!(mint_pair(0xdead_beef_0000_1111), (a, b));

        let mut h = FNV_SEED;
        h = hash_name(h, "T");
        let mut other = FNV_SEED;
        other = hash_name(other, "P");
        assert_ne!(mint_pair(h).0 & !1, mint_pair(other).0 & !1);
    }

    /// A pair counts as one symmetry when both halves are there, and as none
    /// when one has been sliced away. Neither half is symmetric on its own.
    #[test]
    fn a_half_counts_only_with_its_other_half() {
        // One configuration, so the two node ids cannot collide.
        let (coords, nodes, _) = make_poi1(2);
        let (a, m) = (nodes[0].id(), nodes[1].id());
        let one = |n: NodeId| {
            let mut sm = SubMesh::new(coords.clone(), ElementType::POI1);
            sm.add_cell(&[n]).unwrap();
            Handle::new(sm)
        };
        let (sup_a, sup_m) = (one(a), one(m));
        let (id_c, id_ct) = mint_pair(0x5555_5555_5555_5555);
        // C: rows on the multiplier, columns on the constrained node — and Cᵀ
        // the other way round, with the variables crossed.
        let c = SubMatrix::new(
            sup_m.clone(),
            sup_a.clone(),
            vec!["imposed".into()],
            vec!["T".into()],
            DofOrdering::NodesThenVars,
            Symmetry::Half(id_c),
        )
        .unwrap();
        let ct = SubMatrix::new(
            sup_a,
            sup_m,
            vec!["T".into()],
            vec!["imposed".into()],
            DofOrdering::NodesThenVars,
            Symmetry::Half(id_ct),
        )
        .unwrap();
        assert!(!c.is_symmetric(), "a half is not symmetric on its own");

        let mut both = Matrix::empty();
        both.add_sub(Handle::new(c)).unwrap();
        both.add_sub(Handle::new(ct)).unwrap();
        assert!(both.symmetric(), "the pair is complete");

        let halved = both.subset([0]).unwrap();
        assert!(!halved.symmetric(), "one half alone carries no symmetry");
    }

    /// A non-symmetric block over one support still says which DOFs face each
    /// other. The rows and columns are numbered alike, though a constraint read
    /// first puts the multiplier ahead of the forces but behind the
    /// displacements. Two blocks that disagree are no error: each side is
    /// numbered on its own, and every value stays where it was written.
    #[test]
    fn a_non_symmetric_matrix_pairs_its_dofs_where_its_blocks_do() {
        let (coords, nodes, _) = make_poi1(2);
        let (a, m) = (nodes[0].id(), nodes[1].id());
        let one = |n: NodeId| {
            let mut sm = SubMesh::new(coords.clone(), ElementType::POI1);
            sm.add_cell(&[n]).unwrap();
            Handle::new(sm)
        };
        let (at_a, at_m) = (one(a), one(m));
        let block = |rows: &Handle<SubMesh>,
                     cols: &Handle<SubMesh>,
                     duals: &[&str],
                     primals: &[&str],
                     symmetry| {
            let names = |v: &[&str]| v.iter().map(|s| s.to_string()).collect();
            let ordering = DofOrdering::NodesThenVars;
            SubMatrix::new(
                rows.clone(),
                cols.clone(),
                names(duals),
                names(primals),
                ordering,
                symmetry,
            )
            .unwrap()
        };
        let assembled = |blocks: Vec<SubMatrix>| {
            let mut k = Matrix::empty();
            for b in blocks {
                k.add_sub(Handle::new(b)).unwrap();
            }
            k.assemble().unwrap();
            assert!(!k.symmetric());
            k
        };
        let names = |k: &Matrix, keys: DofOrder| -> Vec<String> {
            keys.iter()
                .map(|&d| k.dof_vars()[dof_var(d) as usize].clone())
                .collect()
        };

        // u_y held, then the solid.
        let (id_c, id_ct) = mint_pair(0x7777_7777_7777_7777);
        let mut c = block(&at_m, &at_a, &["imposed"], &["u_y"], Symmetry::Half(id_c));
        c.add_entry(m, "imposed", a, "u_y", 1.0).unwrap();
        let mut ct = block(&at_a, &at_m, &["f_y"], &["lambda"], Symmetry::Half(id_ct));
        ct.add_entry(a, "f_y", m, "lambda", 1.0).unwrap();
        let solid = || {
            let mut s = block(
                &at_a,
                &at_a,
                &["f_x", "f_y"],
                &["u_x", "u_y"],
                Symmetry::None,
            );
            s.add_entry(a, "f_x", a, "u_x", 2.0).unwrap();
            s.add_entry(a, "f_x", a, "u_y", 3.0).unwrap();
            s.add_entry(a, "f_y", a, "u_y", 4.0).unwrap();
            s
        };
        let k = assembled(vec![c, ct, solid()]);
        let (rows, cols) = k.dof_key_orders().unwrap();
        assert_eq!(names(&k, rows), ["imposed", "f_y", "f_x"]);
        assert_eq!(names(&k, cols), ["lambda", "u_y", "u_x"]);

        // f_x faces u_y in one block, u_x in the other.
        let mut coupling = block(&at_a, &at_a, &["f_x"], &["u_y"], Symmetry::None);
        coupling.add_entry(a, "f_x", a, "u_y", 5.0).unwrap();
        let k = assembled(vec![coupling, solid()]);
        assert_eq!(k.get(a, "f_x", a, "u_x").unwrap(), 2.0);
        assert_eq!(k.get(a, "f_x", a, "u_y").unwrap(), 8.0);
        assert_eq!(k.get(a, "f_y", a, "u_y").unwrap(), 4.0);
    }

    /// Once a matrix holding it is assembled, a block takes no more entries:
    /// the values and the solver's cache were computed from them. Before, it
    /// does — and a sum assembles, so it seals too.
    #[test]
    fn an_assembled_matrix_seals_its_blocks() {
        let (_cfg, nodes, sup) = make_poi1(1);
        let a = nodes[0].id();
        let block = || {
            let mut b = SubMatrix::new(
                sup.clone(),
                sup.clone(),
                vec!["q".into()],
                vec!["T".into()],
                DofOrdering::NodesThenVars,
                Symmetry::Full,
            )
            .unwrap();
            b.add_entry(a, "q", a, "T", 2.0).unwrap();
            Handle::new(b)
        };

        let written = block();
        let mut k = Matrix::empty();
        k.add_sub(written.clone()).unwrap();
        written.write().add_entry(a, "q", a, "T", 1.0).unwrap();
        k.assemble().unwrap();
        assert_eq!(k.get(a, "q", a, "T").unwrap(), 3.0);
        let err = written.write().add_entry(a, "q", a, "T", 1.0).unwrap_err();
        assert!(err.to_string().contains("assembled matrix"), "{err}");
        assert_eq!(k.get(a, "q", a, "T").unwrap(), 3.0);

        let summed = block();
        let mut m = Matrix::empty();
        m.add_sub(summed.clone()).unwrap();
        let _sum = (&m + &m).unwrap();
        assert!(summed.write().add_entry(a, "q", a, "T", 1.0).is_err());
    }

    #[test]
    fn add_entry_and_field_names() {
        let (_cfg, nodes, sup) = make_poi1(2);
        let (a, b) = (nodes[0].id(), nodes[1].id());
        let mut m = SubMatrix::new(
            sup.clone(),
            sup,
            vec!["q".into()],
            vec!["T".into()],
            DofOrdering::NodesThenVars,
            Symmetry::None,
        )
        .unwrap();
        m.add_entry(a, "q", a, "T", 2.0).unwrap();
        m.add_entry(a, "q", b, "T", -1.0).unwrap();
        m.add_entry(b, "q", a, "T", -1.0).unwrap();
        m.add_entry(b, "q", b, "T", 2.0).unwrap();
        // dual_vars + primal_vars = 2 distinct names
        assert_eq!(m.field_names().len(), 2);
        assert_eq!(m.n_rows(), 2);
        assert_eq!(m.n_cols(), 2);
        assert_eq!(m.entry_count(), 4);
    }

    #[test]
    fn get_unknown_returns_zero() {
        let (_cfg, nodes, sup) = make_poi1(1);
        let m = SubMatrix::new(
            sup.clone(),
            sup,
            vec!["q".into()],
            vec!["T".into()],
            DofOrdering::NodesThenVars,
            Symmetry::None,
        )
        .unwrap();
        // unknown field → 0.0
        assert_eq!(m.get(nodes[0].id(), "x", nodes[0].id(), "y").unwrap(), 0.0);
    }

    #[test]
    fn get_sums_duplicates() {
        let (_cfg, nodes, sup) = make_poi1(1);
        let a = nodes[0].id();
        let mut m = SubMatrix::new(
            sup.clone(),
            sup,
            vec!["q".into()],
            vec!["T".into()],
            DofOrdering::NodesThenVars,
            Symmetry::None,
        )
        .unwrap();
        m.add_entry(a, "q", a, "T", 2.0).unwrap();
        m.add_entry(a, "q", a, "T", 1.5).unwrap();
        m.add_entry(a, "q", a, "T", -0.5).unwrap();
        assert_eq!(m.get(a, "q", a, "T").unwrap(), 3.0);
    }

    #[test]
    fn to_dmatrix_matches_get() {
        let (_cfg, nodes, sup) = make_poi1(2);
        let (a, b) = (nodes[0].id(), nodes[1].id());
        let mut m = SubMatrix::new(
            sup.clone(),
            sup,
            vec!["q".into()],
            vec!["T".into()],
            DofOrdering::NodesThenVars,
            Symmetry::None,
        )
        .unwrap();
        m.add_entry(a, "q", a, "T", 2.0).unwrap();
        m.add_entry(a, "q", b, "T", -1.0).unwrap();
        m.add_entry(b, "q", a, "T", -1.0).unwrap();
        m.add_entry(b, "q", b, "T", 2.0).unwrap();
        assert_eq!(
            m.to_dmatrix().unwrap(),
            DMatrix::from_row_slice(2, 2, &[2.0, -1.0, -1.0, 2.0])
        );
    }

    #[test]
    fn dump_labels_grid_with_dofs() {
        use crate::dump::{Dump, DumpOptions};
        let (_cfg, nodes, sup) = make_poi1(2);
        let (a, b) = (nodes[0].id(), nodes[1].id());
        let mut m = SubMatrix::new(
            sup.clone(),
            sup,
            vec!["q".into()],
            vec!["T".into()],
            DofOrdering::NodesThenVars,
            Symmetry::None,
        )
        .unwrap();
        m.add_entry(a, "q", a, "T", 2.0).unwrap();
        m.add_entry(a, "q", b, "T", -1.0).unwrap();
        m.add_entry(b, "q", a, "T", -1.0).unwrap();
        m.add_entry(b, "q", b, "T", 2.0).unwrap();

        let s = m.render(&DumpOptions::default());
        let mut lines = s.lines();
        assert_eq!(
            lines.next().unwrap(),
            "SubMatrix: 2 row(s) × 2 col(s), 4 entries"
        );
        // In-line DOF labels on both axes + values at default precision.
        assert!(s.contains(&format!("({a},q)")), "row label:\n{s}");
        assert!(s.contains(&format!("({a},T)")), "col label:\n{s}");
        assert!(s.contains("2.000") && s.contains("-1.000"), "values:\n{s}");
        assert_eq!(
            s.lines().count(),
            6,
            "summary + 2 metadata lines + header + 2 rows:\n{s}"
        );
    }

    #[test]
    fn rectangular_sub_matrix_distinct_row_and_col_supports() {
        let (_cfg_r, row_nodes, row_sup) = make_poi1(2);
        let (_cfg_c, col_nodes, col_sup) = make_poi1(2);
        let mut c = SubMatrix::new(
            row_sup,
            col_sup,
            vec!["T".into()],
            vec!["T".into()],
            DofOrdering::NodesThenVars,
            Symmetry::None,
        )
        .unwrap();
        c.add_entry(row_nodes[0].id(), "T", col_nodes[0].id(), "T", 1.0)
            .unwrap();
        c.add_entry(row_nodes[1].id(), "T", col_nodes[1].id(), "T", 1.0)
            .unwrap();
        assert_eq!(c.n_rows(), 2);
        assert_eq!(c.n_cols(), 2);
        // "T" appears in both dual and primal — field_names deduplicates
        assert_eq!(c.field_names().len(), 1);
    }

    #[test]
    fn iter_entries_preserves_insertion_order() {
        let (_cfg, nodes, sup) = make_poi1(2);
        let (a, b) = (nodes[0].id(), nodes[1].id());
        let mut m = SubMatrix::new(
            sup.clone(),
            sup,
            vec!["q".into()],
            vec!["T".into()],
            DofOrdering::NodesThenVars,
            Symmetry::None,
        )
        .unwrap();
        m.add_entry(a, "q", a, "T", 1.0).unwrap();
        m.add_entry(b, "q", b, "T", 2.0).unwrap();
        m.add_entry(a, "q", a, "T", 3.0).unwrap();
        let entries = m.iter_entries().unwrap();
        assert_eq!(entries.len(), 3);
        assert_eq!(entries[0].4, 1.0);
        assert_eq!(entries[1].4, 2.0);
        assert_eq!(entries[2].4, 3.0);
    }

    #[test]
    fn sub_matrix_mul_and_div_scale_only_the_factor() {
        let (_cfg, nodes, sup) = make_poi1(1);
        let a = nodes[0].id();
        let mut m = SubMatrix::new(
            sup.clone(),
            sup,
            vec!["q".into()],
            vec!["T".into()],
            DofOrdering::NodesThenVars,
            Symmetry::Full,
        )
        .unwrap();
        m.add_entry(a, "q", a, "T", 2.0).unwrap();
        assert_eq!(m.factor(), 1.0);

        // Reference version clones, leaving `m` untouched.
        let scaled = &m * 3.0;
        assert_eq!(scaled.factor(), 3.0);
        assert_eq!(scaled.get(a, "q", a, "T").unwrap(), 6.0);
        assert_eq!(scaled.iter_entries().unwrap()[0].4, 6.0);
        assert_eq!(
            m.get(a, "q", a, "T").unwrap(),
            2.0,
            "reference Mul must not mutate m"
        );

        // Consuming version chains: ×3 then ÷2 ⇒ factor 1.5.
        let halved = scaled / 2.0;
        assert_eq!(halved.factor(), 1.5);
        assert_eq!(halved.get(a, "q", a, "T").unwrap(), 3.0);
        assert_eq!(halved.to_coo().unwrap().values(), &[3.0]);
        assert_eq!(halved.to_csr().unwrap().values(), &[3.0]);
        assert_eq!(halved.to_csc().unwrap().values(), &[3.0]);
        assert_eq!(halved.to_dmatrix().unwrap()[(0, 0)], 3.0);
        // The raw local form is untouched by the factor.
        assert_eq!(halved.local_coo_arrays().2, &[2.0]);
    }

    #[test]
    fn physics_tag_set_empty_multiple_and_other() {
        let (_cfg, nodes, sup) = make_poi1(2);
        let (a, _b) = (nodes[0].id(), nodes[1].id());
        let make = || {
            SubMatrix::new(
                sup.clone(),
                sup.clone(),
                vec!["q".into()],
                vec!["T".into()],
                DofOrdering::NodesThenVars,
                Symmetry::None,
            )
            .unwrap()
        };

        // A fresh block is untagged: nothing tags it.
        let bare = make();
        assert!(bare.physics().is_empty());

        // A coupled block carries several natures; filter matches by containment.
        let mut coupled = make();
        coupled.set_physics(vec![Physics::Mechanical, Physics::Thermal]);
        assert_eq!(coupled.physics(), &[Physics::Mechanical, Physics::Thermal]);

        // An explicit "other" nature is filterable, unlike the empty set.
        let mut other = make();
        other.set_physics(vec![Physics::Other]);

        let mut k = Matrix::empty();
        k.add_sub(Handle::new(bare)).unwrap();
        k.add_sub(Handle::new(coupled)).unwrap();
        k.add_sub(Handle::new(other)).unwrap();
        let _ = a; // silence unused in some build configs

        // Containment: the coupled block appears under both its natures.
        assert_eq!(k.filter(Physics::Mechanical).len(), 1);
        assert_eq!(k.filter(Physics::Thermal).len(), 1);
        // Only the explicitly-tagged block is reached by Other; the bare one never.
        assert_eq!(k.filter(Physics::Other).len(), 1);
        // The aggregate reports every distinct nature present (bare contributes none).
        let present = k.physics();
        assert!(present.contains(&Physics::Mechanical));
        assert!(present.contains(&Physics::Thermal));
        assert!(present.contains(&Physics::Other));
        assert_eq!(present.len(), 3);
    }

    #[test]
    fn sub_debug_and_display() {
        let (_cfg, nodes, sup) = make_poi1(1);
        let a = nodes[0].id();
        let mut m = SubMatrix::new(
            sup.clone(),
            sup,
            vec!["q".into()],
            vec!["T".into()],
            DofOrdering::NodesThenVars,
            Symmetry::Full,
        )
        .unwrap();
        m.add_entry(a, "q", a, "T", 2.0).unwrap();
        let d = format!("{:?}", m);
        assert!(d.contains("SubMatrix"));
        assert!(d.contains("n_rows"));
        assert!(d.contains("symmetry"));
        let s = format!("{}", m);
        assert!(s.contains("SubMatrix"));
        assert!(s.contains("1 row"));
        assert!(s.contains("symmetric"));
    }

    #[test]
    fn dof_ordering_vars_then_nodes() {
        let (_cfg, nodes, sup) = make_poi1(2);
        let (a, b) = (nodes[0].id(), nodes[1].id());
        // 2 vars × 2 nodes = 4×4 block
        let (_cfg2, nodes2, sup2) = make_poi1(2);
        let (c, d) = (nodes2[0].id(), nodes2[1].id());
        let mut m = SubMatrix::new(
            sup,
            sup2,
            vec!["p".into(), "q".into()],
            vec!["u".into(), "v".into()],
            DofOrdering::VarsThenNodes,
            Symmetry::None,
        )
        .unwrap();
        // With VarsThenNodes: row 0 = (p, node_a), row 1 = (p, node_b),
        //                     row 2 = (q, node_a), row 3 = (q, node_b)
        m.add_entry(a, "p", c, "u", 1.0).unwrap();
        m.add_entry(b, "p", d, "v", 2.0).unwrap();
        m.add_entry(a, "q", c, "v", 3.0).unwrap();
        assert_eq!(m.get(a, "p", c, "u").unwrap(), 1.0);
        assert_eq!(m.get(b, "p", d, "v").unwrap(), 2.0);
        assert_eq!(m.get(a, "q", c, "v").unwrap(), 3.0);
        assert_eq!(m.get(b, "q", d, "u").unwrap(), 0.0);

        // row_dofs in VarsThenNodes order: (p,a),(p,b),(q,a),(q,b)
        let rdofs = m.row_dofs();
        assert_eq!(rdofs[0], (a, "p".to_string()));
        assert_eq!(rdofs[1], (b, "p".to_string()));
        assert_eq!(rdofs[2], (a, "q".to_string()));
        assert_eq!(rdofs[3], (b, "q".to_string()));
    }

    #[test]
    fn dof_ordering_nodes_then_vars() {
        let (_cfg, nodes, sup) = make_poi1(2);
        let (a, b) = (nodes[0].id(), nodes[1].id());
        let (_cfg2, nodes2, sup2) = make_poi1(2);
        let (c, _d) = (nodes2[0].id(), nodes2[1].id());
        let mut m = SubMatrix::new(
            sup,
            sup2,
            vec!["p".into(), "q".into()],
            vec!["u".into(), "v".into()],
            DofOrdering::NodesThenVars,
            Symmetry::None,
        )
        .unwrap();
        // With NodesThenVars: row 0 = (node_a, p), row 1 = (node_a, q),
        //                     row 2 = (node_b, p), row 3 = (node_b, q)
        m.add_entry(a, "p", c, "u", 7.0).unwrap();
        assert_eq!(m.get(a, "p", c, "u").unwrap(), 7.0);

        let rdofs = m.row_dofs();
        assert_eq!(rdofs[0], (a, "p".to_string()));
        assert_eq!(rdofs[1], (a, "q".to_string()));
        assert_eq!(rdofs[2], (b, "p".to_string()));
        assert_eq!(rdofs[3], (b, "q".to_string()));
    }

    // ── Matrix (aggregate) tests ────────────────────────────────────────────

    #[test]
    fn empty_aggregate_is_vacuous_symmetric() {
        let m = Matrix::empty();
        assert_eq!(m.n_rows().unwrap(), 0);
        assert_eq!(m.n_cols().unwrap(), 0);
        assert!(m.symmetric());
        assert_eq!(m.entry_count(), 0);
    }

    #[test]
    fn aggregate_unions_dofs_and_sums_at_coincidence() {
        // Single configuration: 5 distinct nodes to avoid NodeId collisions.
        let (coords, nodes, _) = make_poi1(5);
        let (na, ca0, ca1, m0, m1) = (
            nodes[0].id(),
            nodes[1].id(),
            nodes[2].id(),
            nodes[3].id(),
            nodes[4].id(),
        );

        // Block a: 1 row (na) × 2 cols (ca0, ca1) — rectangular, hence `None`:
        // a block that is not square cannot carry any symmetry.
        let mut row_a = SubMesh::new(coords.clone(), ElementType::POI1);
        row_a.add_cell(&[na]).unwrap();
        let mut col_a = SubMesh::new(coords.clone(), ElementType::POI1);
        col_a.add_cell(&[ca0]).unwrap();
        col_a.add_cell(&[ca1]).unwrap();
        let mut a = SubMatrix::new(
            Handle::new(row_a),
            Handle::new(col_a),
            vec!["q".into()],
            vec!["T".into()],
            DofOrdering::NodesThenVars,
            Symmetry::None,
        )
        .unwrap();
        a.add_entry(na, "q", ca0, "T", 2.0).unwrap();
        a.add_entry(na, "q", ca1, "T", -1.0).unwrap();

        // Block b: 2 rows (m0, m1) × 2 cols (m0, m1)
        let mut row_b = SubMesh::new(coords.clone(), ElementType::POI1);
        row_b.add_cell(&[m0]).unwrap();
        row_b.add_cell(&[m1]).unwrap();
        let mut col_b = SubMesh::new(coords.clone(), ElementType::POI1);
        col_b.add_cell(&[m0]).unwrap();
        col_b.add_cell(&[m1]).unwrap();
        let mut b = SubMatrix::new(
            Handle::new(row_b),
            Handle::new(col_b),
            vec!["q".into()],
            vec!["T".into()],
            DofOrdering::NodesThenVars,
            Symmetry::Full,
        )
        .unwrap();
        b.add_entry(m0, "q", m0, "T", 0.5).unwrap();
        b.add_entry(m1, "q", m0, "T", -1.0).unwrap();
        b.add_entry(m1, "q", m1, "T", 2.0).unwrap();

        let mut k = Matrix::empty();
        k.add_sub(Handle::new(a)).unwrap();
        k.add_sub(Handle::new(b)).unwrap();

        // Union of row DOFs: (na,"q"), (m0,"q"), (m1,"q") — 3
        // Union of col DOFs: (ca0,"T"), (ca1,"T"), (m0,"T"), (m1,"T") — 4
        assert_eq!(k.n_rows().unwrap(), 3);
        assert_eq!(k.n_cols().unwrap(), 4);
    }

    #[test]
    fn aggregate_symmetric_is_and_of_subs() {
        let (_cfg, _nodes, sup) = make_poi1(1);
        let a = SubMatrix::new(
            sup.clone(),
            sup.clone(),
            vec!["q".into()],
            vec!["T".into()],
            DofOrdering::NodesThenVars,
            Symmetry::Full,
        )
        .unwrap();
        let b = SubMatrix::new(
            sup.clone(),
            sup,
            vec!["q".into()],
            vec!["T".into()],
            DofOrdering::NodesThenVars,
            Symmetry::None,
        )
        .unwrap();
        let mut k = Matrix::empty();
        k.add_sub(Handle::new(a)).unwrap();
        k.add_sub(Handle::new(b)).unwrap();
        assert!(!k.symmetric());
    }

    #[test]
    fn aggregate_scale_is_isolated_from_the_source_matrix() {
        let (_cfg, nodes, sup) = make_poi1(2);
        let (a, b) = (nodes[0].id(), nodes[1].id());
        let mut blk = SubMatrix::new(
            sup.clone(),
            sup,
            vec!["q".into()],
            vec!["T".into()],
            DofOrdering::NodesThenVars,
            Symmetry::Full,
        )
        .unwrap();
        blk.add_entry(a, "q", a, "T", 2.0).unwrap();
        blk.add_entry(b, "q", b, "T", 3.0).unwrap();
        let mut orig = Matrix::empty();
        orig.add_sub(Handle::new(blk)).unwrap();

        let scaled = &orig * 10.0;

        // A new handle per block — no aliasing with the source's blocks.
        let orig_h = orig.iter().next().unwrap();
        let scaled_h = scaled.iter().next().unwrap();
        assert!(!orig_h.same_object(scaled_h));

        // Values diverge accordingly: the source is untouched.
        assert_eq!(orig.get(a, "q", a, "T").unwrap(), 2.0);
        assert_eq!(orig.get(b, "q", b, "T").unwrap(), 3.0);
        assert_eq!(scaled.get(a, "q", a, "T").unwrap(), 20.0);
        assert_eq!(scaled.get(b, "q", b, "T").unwrap(), 30.0);

        // `/` divides the factor, chaining from the already-scaled matrix.
        let halved = &scaled / 2.0;
        assert_eq!(halved.get(a, "q", a, "T").unwrap(), 10.0);
        assert_eq!(
            scaled.get(a, "q", a, "T").unwrap(),
            20.0,
            "/ must not mutate its source either"
        );
    }

    /// A one-block literal matrix on `sup`, carrying `value` on the diagonal of
    /// each node of `nodes`.
    fn diag(sup: &Handle<SubMesh>, nodes: &[NodeId], value: f64) -> Matrix {
        let mut blk = SubMatrix::new(
            sup.clone(),
            sup.clone(),
            vec!["q".into()],
            vec!["T".into()],
            DofOrdering::NodesThenVars,
            Symmetry::Full,
        )
        .unwrap();
        for &n in nodes {
            blk.add_entry(n, "q", n, "T", value).unwrap();
        }
        let mut m = Matrix::empty();
        m.add_sub(Handle::new(blk)).unwrap();
        m
    }

    /// Scaling an **assembled** matrix carries the CSR along, scaled, instead of
    /// dropping it. What that buys: the result is usable without a second
    /// assembly — which, on a matrix with computed blocks, would re-run every
    /// element kernel to apply one scalar.
    #[test]
    fn scaling_carries_the_assembled_csr() {
        let (_cfg, nodes, sup) = make_poi1(2);
        let (a, b) = (nodes[0].id(), nodes[1].id());
        let mut k = diag(&sup, &[a, b], 2.0);
        k.assemble().unwrap();

        let scaled = &k * 3.0;

        // Assembled on arrival: no `assemble()` in between.
        assert_eq!(scaled.to_csr().unwrap().values(), &[6.0, 6.0]);
        assert_eq!(scaled.get(a, "q", a, "T").unwrap(), 6.0);
        // The sparsity is untouched, so the index arrays are *shared*, not copied.
        let (ka, sa) = (
            k.assembled.as_ref().unwrap(),
            scaled.assembled.as_ref().unwrap(),
        );
        assert!(std::sync::Arc::ptr_eq(
            &ka.csr.row_offsets,
            &sa.csr.row_offsets
        ));
        assert!(std::sync::Arc::ptr_eq(
            &ka.csr.col_indices,
            &sa.csr.col_indices
        ));
        // And the source keeps its own values.
        assert_eq!(k.to_csr().unwrap().values(), &[2.0, 2.0]);

        // An unassembled source still yields an unassembled result.
        let raw = diag(&sup, &[a], 1.0);
        assert!((&raw * 2.0).to_csr().is_err());
    }

    /// The owning `*` rescales a block **no one else holds** where it lies; a
    /// block another matrix shares is rebuilt, so that other matrix is spared.
    #[test]
    fn owned_scaling_reuses_a_block_no_one_else_holds() {
        let (_cfg, nodes, sup) = make_poi1(1);
        let a = nodes[0].id();

        let sole = diag(&sup, &[a], 2.0);
        let slot = sole.iter().next().unwrap().id();
        let scaled = sole * 3.0;
        assert_eq!(
            scaled.iter().next().unwrap().id(),
            slot,
            "sole owner: in place"
        );
        assert_eq!(scaled.get(a, "q", a, "T").unwrap(), 6.0);

        // Now with a second holder of the same block.
        let shared = diag(&sup, &[a], 2.0);
        let alias = shared.subset([0]).unwrap();
        let slot = shared.iter().next().unwrap().id();
        let scaled = shared * 3.0;
        assert_ne!(scaled.iter().next().unwrap().id(), slot, "shared: rebuilt");
        assert_eq!(scaled.get(a, "q", a, "T").unwrap(), 6.0);
        assert_eq!(
            alias.get(a, "q", a, "T").unwrap(),
            2.0,
            "the aliasing matrix is spared"
        );
    }

    /// What parts `+` from `|`: a sum counts a contribution once per handing
    /// over, a union drops a block whose slot it already holds.
    #[test]
    fn sum_counts_a_shared_block_twice_where_union_drops_it() {
        let (_cfg, nodes, sup) = make_poi1(1);
        let a = nodes[0].id();
        let k = diag(&sup, &[a], 2.0);

        let sum = (&k + &k).unwrap();
        assert_eq!(sum.len(), 2);
        assert_eq!(sum.get(a, "q", a, "T").unwrap(), 4.0, "k + k is 2k");

        let mut union = k.union(&k).unwrap();
        union.assemble().unwrap();
        assert_eq!(union.len(), 1);
        assert_eq!(union.get(a, "q", a, "T").unwrap(), 2.0, "k | k is k");

        // The sum shares its operands' blocks — nothing is copied.
        assert!(sum
            .iter()
            .next()
            .unwrap()
            .same_object(k.iter().next().unwrap()));
        // …and leaves the source alone.
        assert_eq!(k.get(a, "q", a, "T").unwrap(), 2.0);
    }

    /// `a - b` adds the negated right-hand side, whose blocks are copies; `a + b`
    /// copies nothing. Both leave their operands alone.
    #[test]
    fn difference_negates_only_the_right_hand_side() {
        let (_cfg, nodes, sup) = make_poi1(1);
        let a = nodes[0].id();
        let x = diag(&sup, &[a], 5.0);
        let y = diag(&sup, &[a], 2.0);

        let d = (&x - &y).unwrap();
        assert_eq!(d.get(a, "q", a, "T").unwrap(), 3.0);
        assert_eq!(
            y.get(a, "q", a, "T").unwrap(),
            2.0,
            "the subtrahend is untouched"
        );
        assert!(!d
            .iter()
            .nth(1)
            .unwrap()
            .same_object(y.iter().next().unwrap()));

        // A matrix minus itself is zero.
        let z = (&x - &x).unwrap();
        assert_eq!(z.get(a, "q", a, "T").unwrap(), 0.0);
    }

    /// The scalar reads on either side, and the unary minus agrees with `× -1`.
    #[test]
    fn scalar_on_the_left_and_unary_minus() {
        let (_cfg, nodes, sup) = make_poi1(1);
        let a = nodes[0].id();
        let k = diag(&sup, &[a], 2.0);

        assert_eq!((2.0 * &k).get(a, "q", a, "T").unwrap(), 4.0);
        assert_eq!((-&k).get(a, "q", a, "T").unwrap(), -2.0);
        assert_eq!(
            (-&k).get(a, "q", a, "T").unwrap(),
            (&k * -1.0).get(a, "q", a, "T").unwrap()
        );

        // On a block too.
        let blk = (*k.iter().next().unwrap().read()).clone();
        assert_eq!((3.0 * &blk).factor(), 3.0);
        assert_eq!((-&blk).factor(), -1.0);
    }

    /// A block and an aggregate mix in a sum, either way round.
    #[test]
    fn a_block_and_a_matrix_mix_in_a_sum() {
        let (_cfg, nodes, sup) = make_poi1(1);
        let a = nodes[0].id();
        let k = diag(&sup, &[a], 2.0);
        let blk = (*k.iter().next().unwrap().read()).clone();

        for s in [(&k + &blk).unwrap(), (&blk + &k).unwrap()] {
            assert_eq!(s.len(), 2);
            assert_eq!(s.get(a, "q", a, "T").unwrap(), 4.0);
        }
        let two_blocks = (&blk + &blk).unwrap();
        assert_eq!(two_blocks.get(a, "q", a, "T").unwrap(), 4.0);

        let d = (&k - &blk).unwrap();
        assert_eq!(d.get(a, "q", a, "T").unwrap(), 0.0);
    }

    /// Two matrices on two `Coords` share node numbers, not nodes: a sum
    /// would read the second body's values under the first's numbering — and
    /// panic once a permutation sorts them out of range. It refuses instead.
    #[test]
    fn sum_refuses_two_coords() {
        let (cfg_a, nodes_a, sup_a) = make_poi1(1);
        let (_cfg_b, nodes_b, sup_b) = make_poi1(2);
        let k_a = diag(&sup_a, &[nodes_a[0].id()], 2.0);
        let k_b = diag(&sup_b, &[nodes_b[0].id(), nodes_b[1].id()], 5.0);
        // The numbers overlap: `nodes_b[0].id()` names a node of each Coords.
        assert_eq!(nodes_a[0].id(), nodes_b[0].id());

        let err = (&k_a + &k_b).unwrap_err();
        assert!(err.to_string().contains("mismatched Coords"), "{err}");
        let err = (&k_a - &k_b).unwrap_err();
        assert!(err.to_string().contains("mismatched Coords"), "{err}");

        // A permutation on the first Coords: the refusal stands where the sum
        // would have indexed the permutation out of bounds.
        cfg_a.write().set_permutation(vec![NodeId(0)]).unwrap();
        let err = (&k_a + &k_b).unwrap_err();
        assert!(err.to_string().contains("mismatched Coords"), "{err}");
    }

    /// A divisor no matrix survives is refused at the operator, not left to
    /// surface as a `NaN` inside the solver.
    #[test]
    #[should_panic(expected = "matrix division by 0")]
    fn division_by_zero_is_refused() {
        let (_cfg, nodes, sup) = make_poi1(1);
        let k = diag(&sup, &[nodes[0].id()], 2.0);
        let _ = &k / 0.0;
    }

    #[test]
    #[should_panic(expected = "non-finite")]
    fn division_by_infinity_is_refused() {
        let (_cfg, nodes, sup) = make_poi1(1);
        let k = diag(&sup, &[nodes[0].id()], 2.0);
        let _ = &k / f64::INFINITY;
    }

    /// `M/dt + K` through the **union**, which stays the way to compose one
    /// operator out of distinct parts (`+` is the algebraic sum — see
    /// `sum_counts_a_shared_block_twice_where_union_drops_it`). `K` carries a
    /// DOF (`c`) that `M` doesn't (mirroring a Dirichlet multiplier row/column,
    /// which only ever enters the stiffness matrix) — the union must still
    /// assemble correctly, leaving that entry untouched by `M`'s contribution.
    #[test]
    fn union_and_reassemble_combines_scaled_mass_with_stiffness() {
        let (coords, nodes, _) = make_poi1(3);
        let (a, b, c) = (nodes[0].id(), nodes[1].id(), nodes[2].id());

        let mut sup_k = SubMesh::new(coords.clone(), ElementType::POI1);
        sup_k.add_cell(&[a]).unwrap();
        sup_k.add_cell(&[b]).unwrap();
        sup_k.add_cell(&[c]).unwrap();
        let sup_k = Handle::new(sup_k);
        let mut k_blk = SubMatrix::new(
            sup_k.clone(),
            sup_k,
            vec!["q".into()],
            vec!["T".into()],
            DofOrdering::NodesThenVars,
            Symmetry::Full,
        )
        .unwrap();
        k_blk.add_entry(a, "q", a, "T", 2.0).unwrap();
        k_blk.add_entry(a, "q", b, "T", -1.0).unwrap();
        k_blk.add_entry(b, "q", a, "T", -1.0).unwrap();
        k_blk.add_entry(b, "q", b, "T", 2.0).unwrap();
        k_blk.add_entry(c, "q", c, "T", 5.0).unwrap(); // Lagrange-only DOF
        let mut k = Matrix::empty();
        k.add_sub(Handle::new(k_blk)).unwrap();

        let mut sup_m = SubMesh::new(coords.clone(), ElementType::POI1);
        sup_m.add_cell(&[a]).unwrap();
        sup_m.add_cell(&[b]).unwrap();
        let sup_m = Handle::new(sup_m);
        let mut m_blk = SubMatrix::new(
            sup_m.clone(),
            sup_m,
            vec!["q".into()],
            vec!["T".into()],
            DofOrdering::NodesThenVars,
            Symmetry::Full,
        )
        .unwrap();
        m_blk.add_entry(a, "q", a, "T", 4.0).unwrap();
        m_blk.add_entry(b, "q", b, "T", 4.0).unwrap();
        let mut m = Matrix::empty();
        m.add_sub(Handle::new(m_blk)).unwrap();

        let dt = 0.5;
        let m_dt = &m / dt; // factor = 1/0.5 = 2 ⇒ diag(8, 8)

        let mut sys = m_dt.union(&k).unwrap();
        sys.assemble().unwrap();

        assert_eq!(sys.n_rows().unwrap(), 3);
        assert_eq!(sys.n_cols().unwrap(), 3);
        assert_eq!(sys.get(a, "q", a, "T").unwrap(), 2.0 + 8.0);
        assert_eq!(sys.get(a, "q", b, "T").unwrap(), -1.0);
        assert_eq!(sys.get(b, "q", a, "T").unwrap(), -1.0);
        assert_eq!(sys.get(b, "q", b, "T").unwrap(), 2.0 + 8.0);
        // Untouched by M (which doesn't carry the c DOF at all).
        assert_eq!(sys.get(c, "q", c, "T").unwrap(), 5.0);
    }

    #[test]
    fn aggregate_to_dmatrix_layout_is_union_first_seen() {
        // Two distinct nodes in the SAME configuration to avoid NodeId collisions.
        let (coords, nodes, _) = make_poi1(2);
        let na = nodes[0].id();
        let nb = nodes[1].id();

        let mut sm_a = SubMesh::new(coords.clone(), ElementType::POI1);
        sm_a.add_cell(&[na]).unwrap();
        let sup_a = Handle::new(sm_a);

        let mut sm_b = SubMesh::new(coords.clone(), ElementType::POI1);
        sm_b.add_cell(&[nb]).unwrap();
        let sup_b = Handle::new(sm_b);

        let mut a = SubMatrix::new(
            sup_a.clone(),
            sup_a,
            vec!["q".into()],
            vec!["T".into()],
            DofOrdering::NodesThenVars,
            Symmetry::None,
        )
        .unwrap();
        a.add_entry(na, "q", na, "T", 2.0).unwrap();

        let mut b = SubMatrix::new(
            sup_b.clone(),
            sup_b,
            vec!["q".into()],
            vec!["T".into()],
            DofOrdering::NodesThenVars,
            Symmetry::None,
        )
        .unwrap();
        b.add_entry(nb, "q", nb, "T", 3.0).unwrap();

        let mut k = Matrix::empty();
        k.add_sub(Handle::new(a)).unwrap();
        k.add_sub(Handle::new(b)).unwrap();
        k.assemble().unwrap();

        let d = k.to_dmatrix().unwrap();
        assert_eq!(d.nrows(), 2);
        assert_eq!(d.ncols(), 2);
        assert_eq!(d[(0, 0)], 2.0);
        assert_eq!(d[(0, 1)], 0.0);
        assert_eq!(d[(1, 0)], 0.0);
        assert_eq!(d[(1, 1)], 3.0);
    }

    #[test]
    fn aggregate_dof_order_follows_permutation() {
        // Same data as the first-seen test: na→2.0, nb→3.0, but a permutation
        // orders nb's DOF before na's (solver order).
        let (coords, nodes, _) = make_poi1(2);
        let na = nodes[0].id();
        let nb = nodes[1].id();

        let mk = |nid| {
            let mut sm = SubMesh::new(coords.clone(), ElementType::POI1);
            sm.add_cell(&[nid]).unwrap();
            Handle::new(sm)
        };
        let sup_a = mk(na);
        let sup_b = mk(nb);
        let mut a = SubMatrix::new(
            sup_a.clone(),
            sup_a,
            vec!["q".into()],
            vec!["T".into()],
            DofOrdering::NodesThenVars,
            Symmetry::None,
        )
        .unwrap();
        a.add_entry(na, "q", na, "T", 2.0).unwrap();
        let mut b = SubMatrix::new(
            sup_b.clone(),
            sup_b,
            vec!["q".into()],
            vec!["T".into()],
            DofOrdering::NodesThenVars,
            Symmetry::None,
        )
        .unwrap();
        b.add_entry(nb, "q", nb, "T", 3.0).unwrap();

        let mut k = Matrix::empty();
        k.add_sub(Handle::new(a)).unwrap();
        k.add_sub(Handle::new(b)).unwrap();

        // Transposition of the identity ⇒ nb sorts before na.
        let n_nodes = coords.read().node_count();
        let mut perm: Vec<NodeId> = (0..n_nodes as u32).map(NodeId).collect();
        perm.swap(na.0 as usize, nb.0 as usize);
        coords.write().set_permutation(perm).unwrap();

        k.assemble().unwrap();

        let rows = k.row_dofs().unwrap();
        assert_eq!(rows[0], (nb, "q".to_string()));
        assert_eq!(rows[1], (na, "q".to_string()));
        let d = k.to_dmatrix().unwrap();
        assert_eq!(d[(0, 0)], 3.0); // nb first
        assert_eq!(d[(1, 1)], 2.0); // na second
    }

    #[test]
    fn unassembled_yields_error() {
        let (_cfg, nodes, sup) = make_poi1(1);
        let a = nodes[0].id();
        let mut m = SubMatrix::new(
            sup.clone(),
            sup,
            vec!["q".into()],
            vec!["T".into()],
            DofOrdering::NodesThenVars,
            Symmetry::None,
        )
        .unwrap();
        m.add_entry(a, "q", a, "T", 1.0).unwrap();
        let mut k = Matrix::empty();
        k.add_sub(Handle::new(m)).unwrap();
        // must not succeed before assembly
        assert!(k.to_csr().is_err());
        assert!(k.to_dmatrix().is_err());
        k.assemble().unwrap();
        assert!(k.to_csr().is_ok());
    }

    #[test]
    fn aggregate_of_row_blocks_assembles_both() {
        let (_cfg_a, nodes_a, sup_a) = make_poi1(2);
        let (na0, na1) = (nodes_a[0].id(), nodes_a[1].id());
        // row block a: only node na0 as row
        let mut row_a = SubMesh::new(sup_a.read().coords(), ElementType::POI1);
        row_a.add_cell(&[na0]).unwrap();
        let row_a_h = Handle::new(row_a);

        // One row against a two-node column support: rectangular, so `None`.
        let mut a = SubMatrix::new(
            row_a_h,
            sup_a.clone(),
            vec!["q".into()],
            vec!["T".into()],
            DofOrdering::NodesThenVars,
            Symmetry::None,
        )
        .unwrap();
        a.add_entry(na0, "q", na0, "T", 2.0).unwrap();
        a.add_entry(na0, "q", na1, "T", -1.0).unwrap();

        let mut row_b = SubMesh::new(sup_a.read().coords(), ElementType::POI1);
        row_b.add_cell(&[na1]).unwrap();
        let row_b_h = Handle::new(row_b);

        let mut b = SubMatrix::new(
            row_b_h,
            sup_a,
            vec!["q".into()],
            vec!["T".into()],
            DofOrdering::NodesThenVars,
            Symmetry::None,
        )
        .unwrap();
        b.add_entry(na1, "q", na0, "T", -1.0).unwrap();
        b.add_entry(na1, "q", na1, "T", 2.0).unwrap();

        let mut k = Matrix::empty();
        k.add_sub(Handle::new(a)).unwrap();
        k.add_sub(Handle::new(b)).unwrap();
        k.assemble().unwrap();

        assert_eq!(
            k.to_dmatrix().unwrap(),
            DMatrix::from_row_slice(2, 2, &[2.0, -1.0, -1.0, 2.0])
        );
    }

    #[test]
    fn aggregate_mul_field_and_its_operator() {
        use crate::containers::node_field::{NodeField, SubNodeField};

        // K = [[2,-1],[-1,2]] with dual rows "q" and primal columns "T".
        let (_cfg, nodes, sup) = make_poi1(2);
        let (a, b) = (nodes[0].id(), nodes[1].id());
        let mut sm = SubMatrix::new(
            sup.clone(),
            sup.clone(),
            vec!["q".into()],
            vec!["T".into()],
            DofOrdering::NodesThenVars,
            Symmetry::Full,
        )
        .unwrap();
        sm.add_entry(a, "q", a, "T", 2.0).unwrap();
        sm.add_entry(a, "q", b, "T", -1.0).unwrap();
        sm.add_entry(b, "q", a, "T", -1.0).unwrap();
        sm.add_entry(b, "q", b, "T", 2.0).unwrap();
        let mut k = Matrix::empty();
        k.add_sub(Handle::new(sm)).unwrap();
        k.assemble().unwrap();

        // x = T:[1, 2] over both column nodes ⇒ y = K·x = [0, 3] at the "q" rows.
        let mut x_sub = SubNodeField::from_poi1(&sup, vec!["T".into()]).unwrap();
        x_sub.set_value(a, "T", 1.0).unwrap();
        x_sub.set_value(b, "T", 2.0).unwrap();
        let x = NodeField::from_sub(x_sub);

        let y = k.mul_field(&x).unwrap();
        assert_eq!(y.value(a, "q").unwrap(), 0.0);
        assert_eq!(y.value(b, "q").unwrap(), 3.0);
        // The result lives on the row DOFs — component is "q", not "T".
        assert!(y.value_opt(a, "T").is_none());

        // The `*` operator is sugar for `mul_field`.
        let y_op = (&k * &x).unwrap();
        assert_eq!(y_op.value(a, "q").unwrap(), 0.0);
        assert_eq!(y_op.value(b, "q").unwrap(), 3.0);

        // A column DOF the field does not define contributes 0: with only
        // T(a)=3 set, y = K·[3, 0] = [6, -3].
        let mut x2_sub = SubNodeField::from_poi1(&sup, vec!["T".into()]).unwrap();
        x2_sub.set_value(a, "T", 3.0).unwrap();
        let x2 = NodeField::from_sub(x2_sub);
        let y2 = k.mul_field(&x2).unwrap();
        assert_eq!(y2.value(a, "q").unwrap(), 6.0);
        assert_eq!(y2.value(b, "q").unwrap(), -3.0);
    }

    /// `K · x` reads `x` at the matrix's column DOFs — node numbers. A field
    /// on another `Coords` shares those numbers, not the nodes: refused.
    #[test]
    fn mul_field_refuses_a_field_on_another_coords() {
        let (_cfg, nodes, sup) = make_poi1(2);
        let a = nodes[0].id();
        let mut k = diag(&sup, &[a], 2.0);
        k.assemble().unwrap();

        let (_cfg_b, nodes_b, sup_b) = make_poi1(2);
        let mut x_b_sub = SubNodeField::from_poi1(&sup_b, vec!["T".into()]).unwrap();
        x_b_sub.set_value(nodes_b[0].id(), "T", 1.0).unwrap();
        let x_b = NodeField::from_sub(x_b_sub);
        assert_eq!(nodes_b[0].id(), a, "the numbers overlap");

        let err = k.mul_field(&x_b).unwrap_err();
        assert!(err.to_string().contains("mismatched Coords"), "{err}");

        // The matrix's own field stands on its Coords: nothing refused.
        let mut x_sub = SubNodeField::from_poi1(&sup, vec!["T".into()]).unwrap();
        x_sub.set_value(a, "T", 1.0).unwrap();
        let y = k.mul_field(&NodeField::from_sub(x_sub)).unwrap();
        assert_eq!(y.value(a, "q").unwrap(), 2.0);
    }

    #[test]
    fn aggregate_entries_concatenates_blocks() {
        // Two blocks, one node each, on one `Coords`.
        let (_cfg, nodes, _) = make_poi1(2);
        let (na, nb) = (nodes[0].id(), nodes[1].id());
        let sup_a = Handle::new(SubMesh::poi1_from_node_ids(nodes[0].coords(), &[na]).unwrap());
        let sup_b = Handle::new(SubMesh::poi1_from_node_ids(nodes[1].coords(), &[nb]).unwrap());

        let mut a = SubMatrix::new(
            sup_a.clone(),
            sup_a,
            vec!["q".into()],
            vec!["T".into()],
            DofOrdering::NodesThenVars,
            Symmetry::None,
        )
        .unwrap();
        a.add_entry(na, "q", na, "T", 1.0).unwrap();

        let mut b = SubMatrix::new(
            sup_b.clone(),
            sup_b,
            vec!["q".into()],
            vec!["T".into()],
            DofOrdering::NodesThenVars,
            Symmetry::None,
        )
        .unwrap();
        b.add_entry(nb, "q", nb, "T", 2.0).unwrap();

        let mut k = Matrix::empty();
        k.add_sub(Handle::new(a)).unwrap();
        k.add_sub(Handle::new(b)).unwrap();

        let entries = k.iter_entries().unwrap();
        assert_eq!(entries.len(), 2);
        assert_eq!(entries[0].4, 1.0);
        assert_eq!(entries[1].4, 2.0);
    }

    #[test]
    fn aggregate_debug_and_display() {
        let (_cfg, nodes, sup) = make_poi1(1);
        let a_id = nodes[0].id();
        let mut a = SubMatrix::new(
            sup.clone(),
            sup,
            vec!["q".into()],
            vec!["T".into()],
            DofOrdering::NodesThenVars,
            Symmetry::Full,
        )
        .unwrap();
        a.add_entry(a_id, "q", a_id, "T", 2.0).unwrap();
        let mut k = Matrix::empty();
        k.add_sub(Handle::new(a)).unwrap();
        let d = format!("{:?}", k);
        assert!(d.contains("Matrix"));
        let s = format!("{}", k);
        assert!(s.contains("Matrix"));
        assert!(s.contains("1 row"));
        assert!(s.contains("symmetric"));
    }

    // ── field_from_{col,row}_values ─────────────────────────────────────────

    /// Saddle-point-shaped aggregate (K, C, Cᵀ): the output has one zone per
    /// distinct column support, **sharing the blocks' own handles**, and every
    /// column DOF reads back its slot in the flat vector.
    #[test]
    fn field_from_col_values_shares_block_supports_and_orders_values() {
        // Two supports on one Coords: phys (2 nodes) and mult (1 node).
        let coords = Handle::new(Coords::new(1).unwrap());
        let phys_nodes: Vec<Node> = (0..2)
            .map(|i| Node::create_in(coords.clone(), &[i as f64]).unwrap())
            .collect();
        let mult_node = Node::create_in(coords.clone(), &[10.0]).unwrap();
        let phys = {
            let mut sm = SubMesh::new(coords.clone(), ElementType::POI1);
            for n in &phys_nodes {
                sm.add_cell(&[n.id()]).unwrap();
            }
            Handle::new(sm)
        };
        let mult = {
            let mut sm = SubMesh::new(coords.clone(), ElementType::POI1);
            sm.add_cell(&[mult_node.id()]).unwrap();
            Handle::new(sm)
        };

        // K (phys × phys), C (mult × phys), Cᵀ (phys × mult).
        let mut k = SubMatrix::new(
            phys.clone(),
            phys.clone(),
            vec!["q".into()],
            vec!["T".into()],
            DofOrdering::NodesThenVars,
            Symmetry::Full,
        )
        .unwrap();
        k.add_entry(phys_nodes[0].id(), "q", phys_nodes[0].id(), "T", 1.0)
            .unwrap();
        let mut c = SubMatrix::new(
            mult.clone(),
            phys.clone(),
            vec!["imposed".into()],
            vec!["T".into()],
            DofOrdering::NodesThenVars,
            Symmetry::None,
        )
        .unwrap();
        c.add_entry(mult_node.id(), "imposed", phys_nodes[0].id(), "T", 1.0)
            .unwrap();
        let mut ct = SubMatrix::new(
            phys.clone(),
            mult.clone(),
            vec!["q".into()],
            vec!["lambda".into()],
            DofOrdering::NodesThenVars,
            Symmetry::None,
        )
        .unwrap();
        ct.add_entry(phys_nodes[0].id(), "q", mult_node.id(), "lambda", 1.0)
            .unwrap();

        let mut m = Matrix::empty();
        m.add_sub(Handle::new(k)).unwrap();
        m.add_sub(Handle::new(c)).unwrap();
        m.add_sub(Handle::new(ct)).unwrap();

        // Not assembled yet ⇒ error.
        assert!(m.field_from_col_values(&[0.0]).is_err());
        m.assemble().unwrap();

        // x holds its own flat index at every column DOF.
        let col_dofs = m.col_dofs().unwrap();
        let x: Vec<f64> = (0..col_dofs.len()).map(|i| i as f64).collect();
        let f = m.field_from_col_values(&x).unwrap();

        // One zone per distinct column support (phys ← K+C, mult ← Cᵀ),
        // each sharing the block's own handle — nothing rebuilt.
        assert_eq!(f.len(), 2);
        assert!(f.get(0).unwrap().read().support().same_object(&phys));
        assert!(f.get(1).unwrap().read().support().same_object(&mult));

        // Every column DOF reads back its slot; the aggregate is coherent.
        for (i, (nid, var)) in col_dofs.iter().enumerate() {
            assert_eq!(f.value(*nid, var).unwrap(), i as f64);
        }
        f.check().unwrap();

        // Wrong vector length is rejected.
        assert!(m.field_from_col_values(&x[..1]).is_err());
    }

    /// Two blocks on the **same** column support with different primal vars:
    /// one output zone carrying the union of the variables.
    #[test]
    fn field_from_col_values_unions_vars_on_a_shared_support() {
        use crate::containers::field::SubField;
        let (_cfg, nodes, sup) = make_poi1(2);
        let mut a = SubMatrix::new(
            sup.clone(),
            sup.clone(),
            vec!["q".into()],
            vec!["T".into()],
            DofOrdering::NodesThenVars,
            Symmetry::None,
        )
        .unwrap();
        a.add_entry(nodes[0].id(), "q", nodes[0].id(), "T", 1.0)
            .unwrap();
        let mut b = SubMatrix::new(
            sup.clone(),
            sup.clone(),
            vec!["r".into()],
            vec!["P".into()],
            DofOrdering::NodesThenVars,
            Symmetry::None,
        )
        .unwrap();
        b.add_entry(nodes[1].id(), "r", nodes[1].id(), "P", 1.0)
            .unwrap();

        let mut m = Matrix::empty();
        m.add_sub(Handle::new(a)).unwrap();
        m.add_sub(Handle::new(b)).unwrap();
        m.assemble().unwrap();

        let col_dofs = m.col_dofs().unwrap();
        let x: Vec<f64> = (0..col_dofs.len()).map(|i| 10.0 + i as f64).collect();
        let f = m.field_from_col_values(&x).unwrap();

        assert_eq!(f.len(), 1, "same support ⇒ one zone");
        {
            let z = f.get(0).unwrap().read();
            assert!(z.support().same_object(&sup));
            assert_eq!(SubField::components(&*z), &["T", "P"]);
        }
        for (i, (nid, var)) in col_dofs.iter().enumerate() {
            assert_eq!(f.value(*nid, var).unwrap(), 10.0 + i as f64);
        }
    }

    /// `row_mesh` / `col_mesh` expose the blocks' supports (shared handles,
    /// deduplicated); a field `restrict`ed onto them lands on those very
    /// supports, so it combines zone by zone with `mul_field`'s output —
    /// the external-forces-minus-internal-forces pattern.
    #[test]
    fn row_mesh_enables_zone_aligned_residual() {
        use crate::containers::node_field::SubNodeField;
        // Saddle-point shape: phys (2 nodes) and mult (1 node) supports.
        let coords = Handle::new(Coords::new(1).unwrap());
        let n0 = Node::create_in(coords.clone(), &[0.0]).unwrap();
        let n1 = Node::create_in(coords.clone(), &[1.0]).unwrap();
        let nm = Node::create_in(coords.clone(), &[10.0]).unwrap();
        let phys = {
            let mut sm = SubMesh::new(coords.clone(), ElementType::POI1);
            sm.add_cell(&[n0.id()]).unwrap();
            sm.add_cell(&[n1.id()]).unwrap();
            Handle::new(sm)
        };
        let mult = {
            let mut sm = SubMesh::new(coords.clone(), ElementType::POI1);
            sm.add_cell(&[nm.id()]).unwrap();
            Handle::new(sm)
        };
        // K (phys × phys) and C (mult × phys): row supports {phys, mult},
        // col supports {phys} — K and C share the phys column support.
        let mut k = SubMatrix::new(
            phys.clone(),
            phys.clone(),
            vec!["q".into()],
            vec!["T".into()],
            DofOrdering::NodesThenVars,
            Symmetry::Full,
        )
        .unwrap();
        k.add_entry(n0.id(), "q", n0.id(), "T", 2.0).unwrap();
        k.add_entry(n1.id(), "q", n1.id(), "T", 2.0).unwrap();
        let mut c = SubMatrix::new(
            mult.clone(),
            phys.clone(),
            vec!["imposed".into()],
            vec!["T".into()],
            DofOrdering::NodesThenVars,
            Symmetry::None,
        )
        .unwrap();
        c.add_entry(nm.id(), "imposed", n0.id(), "T", 1.0).unwrap();
        let mut m = Matrix::empty();
        m.add_sub(Handle::new(k)).unwrap();
        m.add_sub(Handle::new(c)).unwrap();

        // Meshes: available before assembly, deduplicated, sharing the handles.
        let rm = m.row_mesh().unwrap();
        assert_eq!(rm.len(), 2);
        assert!(rm.get(0).unwrap().same_object(&phys));
        assert!(rm.get(1).unwrap().same_object(&mult));
        let cm = m.col_mesh().unwrap();
        assert_eq!(cm.len(), 1, "K and C share the phys column support");
        assert!(cm.get(0).unwrap().same_object(&phys));

        m.assemble().unwrap();

        // f_int = A · x with x: T = [1, 1] on phys.
        let x = NodeField::from_sub(
            SubNodeField::from_poi1(&phys, vec!["T".into()])
                .map(|mut s| {
                    s.set_value(n0.id(), "T", 1.0).unwrap();
                    s.set_value(n1.id(), "T", 1.0).unwrap();
                    s
                })
                .unwrap(),
        );
        let f_int = m.mul_field(&x).unwrap();

        // External forces on their own support (as `flux` would build them),
        // projected onto the matrix's row mesh: lands on the blocks' handles.
        let f_ext = {
            let mut sm = SubMesh::new(coords.clone(), ElementType::POI1);
            sm.add_cell(&[n0.id()]).unwrap();
            sm.add_cell(&[n1.id()]).unwrap();
            let mut s = SubNodeField::from_poi1(&Handle::new(sm), vec!["q".into()]).unwrap();
            s.set_value(n0.id(), "q", 5.0).unwrap();
            s.set_value(n1.id(), "q", 5.0).unwrap();
            NodeField::from_sub(s)
        };
        let f_ext_r = crate::ops::node_field::restrict(&f_ext, &rm).unwrap();
        for (za, zb) in f_ext_r.iter().zip(f_int.iter()) {
            let sa = za.read().support();
            let sb = zb.read().support();
            assert!(
                sa.same_object(&sb),
                "restrict must land on the block supports"
            );
        }

        // Zone-aligned residual: q combines (not passthrough) on phys.
        // K·x: q = 2 at n0 and n1; C·x contributes imposed = 1 at nm.
        let r = (&f_ext_r - &f_int).unwrap();
        assert_eq!(r.value(n0.id(), "q").unwrap(), 3.0); // 5 − 2 ⇒ aligned
        assert_eq!(r.value(n1.id(), "q").unwrap(), 3.0);
        // `imposed` exists on the f_int side only (restrict carries the
        // source field's components) ⇒ union semantics pass it through RAW
        // (+1, not −1) — the documented `merge_components` behaviour.
        assert_eq!(r.value(nm.id(), "imposed").unwrap(), 1.0);

        // Strict residual (every component subtracted, missing read as 0):
        // reproject onto f_int's exact supports AND components.
        let f_ext_like = crate::ops::node_field::restrict_like(&f_ext, &f_int).unwrap();
        let r2 = (&f_ext_like - &f_int).unwrap();
        assert_eq!(r2.value(n0.id(), "q").unwrap(), 3.0);
        assert_eq!(r2.value(nm.id(), "imposed").unwrap(), -1.0); // 0 − 1
    }

    /// Row-side twin: zones on the blocks' row supports, dual variables.
    #[test]
    fn field_from_row_values_uses_row_supports_and_dual_vars() {
        let coords = Handle::new(Coords::new(1).unwrap());
        let r0 = Node::create_in(coords.clone(), &[0.0]).unwrap();
        let r1 = Node::create_in(coords.clone(), &[1.0]).unwrap();
        let c0 = Node::create_in(coords.clone(), &[2.0]).unwrap();
        let sup_r = {
            let mut sm = SubMesh::new(coords.clone(), ElementType::POI1);
            sm.add_cell(&[r0.id()]).unwrap();
            sm.add_cell(&[r1.id()]).unwrap();
            Handle::new(sm)
        };
        let sup_c = {
            let mut sm = SubMesh::new(coords.clone(), ElementType::POI1);
            sm.add_cell(&[c0.id()]).unwrap();
            Handle::new(sm)
        };
        let mut blk = SubMatrix::new(
            sup_r.clone(),
            sup_c,
            vec!["q".into()],
            vec!["T".into()],
            DofOrdering::NodesThenVars,
            Symmetry::None,
        )
        .unwrap();
        blk.add_entry(r0.id(), "q", c0.id(), "T", 1.0).unwrap();

        let mut m = Matrix::empty();
        m.add_sub(Handle::new(blk)).unwrap();
        m.assemble().unwrap();

        let f = m.field_from_row_values(&[3.0, 7.0]).unwrap();
        assert_eq!(f.len(), 1);
        assert!(f.get(0).unwrap().read().support().same_object(&sup_r));
        assert_eq!(f.value(r0.id(), "q").unwrap(), 3.0);
        assert_eq!(f.value(r1.id(), "q").unwrap(), 7.0);
    }
}
