//! Per-physics implementations of [`crate::containers::model::SubModel`]
//! variants.
//!
//! Each file here owns the **specifics** of one physics: a struct holding
//! its supports (FE spaces, materials, node sets) plus an [`impl SubModelKind`]
//! carrying *all* of its behaviour — variable names, material contract,
//! local assembly, and rendering. The
//! [`crate::containers::model::SubModel`] enum exists **only** for storage
//! and serialization; it dispatches every call through
//! [`SubModel::as_kind`](crate::containers::model::SubModel::as_kind)
//! so no generic code (the assembler, `Dump`, …) ever needs a per-variant
//! `match`.
//!
//! # Adding a new physics
//!
//! 1. add `models/<name>.rs` with a struct + `impl SubModelKind` (and a
//!    `new(...)` constructor doing any build-time work);
//! 2. add one variant to [`crate::containers::model::SubModel`];
//! 3. add one arm to
//!    [`SubModel::as_kind`](crate::containers::model::SubModel::as_kind);
//! 4. declare the parent-level operator with
//!    [`physics_operator!`](crate::physics_operator) **in the same file**: it
//!    emits the Rust operator *and* its `#[pyfunction]`, so nothing is written
//!    by hand under `py/`;
//! 5. raccord: `pub use` in [`crate::ops::model`], and the registration in the
//!    (flat) `#[pymodule]` of `lib.rs`.
//!
//! Everything else is generic. See the book chapter *"Ajouter une physique"*
//! for the full walkthrough.

use crate::aggregate::Aggregate;
use crate::containers::element_field::SubElementField;
use crate::containers::field::SubField;
use crate::containers::finite_element_space::SubFiniteElementSpace;
use crate::containers::matrix::Symmetry;
use crate::containers::matrix::{DofOrdering, SubMatrix};
use crate::containers::model::SubModel;
use crate::containers::node_field::NodeField;
use crate::error::{PyrucastError, Result};
use crate::handle::{Handle, ReadGuards};
use crate::named::Named;
use serde::{Deserialize, Serialize};

pub mod acoustic_fluid;
pub mod beam;
pub mod boundary_transfer;
pub mod contact;
pub mod continuum;
pub mod damage;
pub mod dirichlet;
pub mod elasticity;
pub mod embedded;
pub mod fluid_structure;
pub mod flux;
pub mod frame;
pub mod frame3d;
pub mod interface_transfer;
pub mod kernel;
pub mod mean_value;
pub mod mfront;
pub mod mpc;
pub mod plasticity;
pub mod radiation;
pub mod relations;
pub mod scalar_diffusion;
pub mod shell;
pub mod symmetry;
pub mod tensor;
pub mod transfer;
pub mod truss;

pub use kernel::{CellGeom, KernelCell};

/// The kind of element matrix a physics contributes — the discriminant that
/// makes the whole assembly pipeline (recipe → scatter → per-kind pattern cache)
/// matrix-agnostic. One `assemble_*` entry point per variant
/// ([`crate::ops::matrix`]) drives the **same** machinery with a different
/// per-element kernel; a physics that has no term for a given kind contributes
/// nothing (its [`matrix_layout`](crate::containers::model::SubModel::matrix_layout) returns `None`).
///
/// ```
/// # use pyrucast::models::symmetry::MaterialSymmetry;
/// # use pyrucast::aggregate::Aggregate;
/// # use pyrucast::atoms::{ElementType, Node};
/// # use pyrucast::containers::finite_element_space::FiniteElementSpace;
/// # use pyrucast::containers::mesh::{Mesh, SubMesh};
/// # use pyrucast::containers::model::{Model, SubModel};
/// # use pyrucast::coords::Coords;
/// # use pyrucast::handle::Handle;
/// # use pyrucast::models::{MatrixKind, RelationSense, SubModelKind};
/// # use pyrucast::ops::mesh;
/// # let coords = Handle::new(Coords::new(2).unwrap());
/// # let n: Vec<Node> = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]
/// #     .iter().map(|p| Node::create_in(coords.clone(), p).unwrap()).collect();
/// # let mut sm = SubMesh::new(coords.clone(), ElementType::TRI3);
/// # sm.add_cell(&[n[0].id(), n[1].id(), n[2].id()]).unwrap();
/// # let fes = FiniteElementSpace::lagrange1(&Mesh::from_submesh(sm)).unwrap();
/// # let zone = fes.get(0).unwrap();
/// # let imposed = mesh::poi1_from_nodes(&n[..1]).unwrap();
/// # let volume = SubModel::heat_conduction(zone.clone(), MaterialSymmetry::Isotropic).unwrap();
/// # let target = pyrucast::ops::model::heat_conduction(&fes, MaterialSymmetry::Isotropic).unwrap();
/// # let support = SubModel::dirichlet(&imposed, &target, "T", RelationSense::Equality).unwrap();
/// // Four matrix kinds and **one single** machinery: the per-element kernel
/// // differs, everything else is shared. A physics with no term for a kind
/// // contributes nothing to it.
/// assert_eq!(MatrixKind::COUNT, 4);
/// assert_eq!(MatrixKind::Stiffness.index(), 0);
/// assert!(volume.matrix_layout(MatrixKind::Stiffness).is_some());
/// // A constraint has no matrix layout: it goes through `contributions`, not
/// // through an element kernel.
/// assert!(support.matrix_layout(MatrixKind::Stiffness).is_none());
/// # Ok::<(), pyrucast::PyrucastError>(())
/// ```
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum MatrixKind {
    /// Stiffness / conductivity `K` — `∫ Bᵀ D B`.
    #[default]
    Stiffness,
    /// Mass / capacity `M` — `∫ ρ Nᵀ N`.
    Mass,
    /// Geometric (initial-stress) stiffness `K_g` — `∫ Gᵀ σ̂ G`.
    Geometric,
    /// Consistent tangent `K_t` — `∫ Bᵀ D_alg B`.
    Tangent,
}

impl MatrixKind {
    /// Number of variants — the width of the per-kind pattern cache.
    ///
    /// ```
    /// # use pyrucast::models::symmetry::MaterialSymmetry;
    /// # use pyrucast::aggregate::Aggregate;
    /// # use pyrucast::atoms::{ElementType, Node};
    /// # use pyrucast::containers::finite_element_space::FiniteElementSpace;
    /// # use pyrucast::containers::mesh::{Mesh, SubMesh};
    /// # use pyrucast::containers::model::{Model, SubModel};
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # use pyrucast::models::{MatrixKind, RelationSense, SubModelKind};
    /// # use pyrucast::ops::mesh;
    /// # let coords = Handle::new(Coords::new(2).unwrap());
    /// # let n: Vec<Node> = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]
    /// #     .iter().map(|p| Node::create_in(coords.clone(), p).unwrap()).collect();
    /// # let mut sm = SubMesh::new(coords.clone(), ElementType::TRI3);
    /// # sm.add_cell(&[n[0].id(), n[1].id(), n[2].id()]).unwrap();
    /// # let fes = FiniteElementSpace::lagrange1(&Mesh::from_submesh(sm)).unwrap();
    /// # let zone = fes.get(0).unwrap();
    /// # let imposed = mesh::poi1_from_nodes(&n[..1]).unwrap();
    /// # let volume = SubModel::heat_conduction(zone.clone(), MaterialSymmetry::Isotropic).unwrap();
    /// # let target = pyrucast::ops::model::heat_conduction(&fes, MaterialSymmetry::Isotropic).unwrap();
    /// # let support = SubModel::dirichlet(&imposed, &target, "T", RelationSense::Equality).unwrap();
    /// // Four matrix kinds and **one single** machinery: the per-element kernel
    /// // differs, everything else is shared. A physics with no term for a kind
    /// // contributes nothing to it.
    /// assert_eq!(MatrixKind::COUNT, 4);
    /// assert_eq!(MatrixKind::Stiffness.index(), 0);
    /// assert!(volume.matrix_layout(MatrixKind::Stiffness).is_some());
    /// // A constraint has no matrix layout: it goes through `contributions`, not
    /// // through an element kernel.
    /// assert!(support.matrix_layout(MatrixKind::Stiffness).is_none());
    /// # Ok::<(), pyrucast::PyrucastError>(())
    /// ```
    pub const COUNT: usize = 4;

    /// Dense index in `0..COUNT`, for indexing per-kind caches.
    ///
    /// ```
    /// # use pyrucast::models::symmetry::MaterialSymmetry;
    /// # use pyrucast::aggregate::Aggregate;
    /// # use pyrucast::atoms::{ElementType, Node};
    /// # use pyrucast::containers::finite_element_space::FiniteElementSpace;
    /// # use pyrucast::containers::mesh::{Mesh, SubMesh};
    /// # use pyrucast::containers::model::{Model, SubModel};
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # use pyrucast::models::{MatrixKind, RelationSense, SubModelKind};
    /// # use pyrucast::ops::mesh;
    /// # let coords = Handle::new(Coords::new(2).unwrap());
    /// # let n: Vec<Node> = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]
    /// #     .iter().map(|p| Node::create_in(coords.clone(), p).unwrap()).collect();
    /// # let mut sm = SubMesh::new(coords.clone(), ElementType::TRI3);
    /// # sm.add_cell(&[n[0].id(), n[1].id(), n[2].id()]).unwrap();
    /// # let fes = FiniteElementSpace::lagrange1(&Mesh::from_submesh(sm)).unwrap();
    /// # let zone = fes.get(0).unwrap();
    /// # let imposed = mesh::poi1_from_nodes(&n[..1]).unwrap();
    /// # let volume = SubModel::heat_conduction(zone.clone(), MaterialSymmetry::Isotropic).unwrap();
    /// # let target = pyrucast::ops::model::heat_conduction(&fes, MaterialSymmetry::Isotropic).unwrap();
    /// # let support = SubModel::dirichlet(&imposed, &target, "T", RelationSense::Equality).unwrap();
    /// // The index serves as the rank in the pattern cache, one per kind.
    /// assert!(MatrixKind::Stiffness.index() < MatrixKind::COUNT);
    /// # Ok::<(), pyrucast::PyrucastError>(())
    /// ```
    pub const fn index(self) -> usize {
        self as usize
    }
}

/// How a physics obtains its consistent tangent — a property of the **law**,
/// declared once, not re-derived at every Gauss point.
///
/// Purely **informative**: nothing branches on it. The guard against paying for
/// a tangent is having to call [`crate::ops::matrix::tangent`] at all. What this
/// buys is that a caller can know the price *before* paying it — a Newton loop
/// facing a `Numerical` law may legitimately prefer the elastic stiffness as its
/// iteration operator.
///
/// ```
/// # use pyrucast::models::TangentSource;
/// # use pyrucast::models::plasticity::law::PlasticLaw;
/// // Only two laws have a closed form; the others derive the radial return by
/// // central differences — twelve return maps per Gauss point.
/// assert_eq!(PlasticLaw::Perfect.tangent_source(), TangentSource::Analytic);
/// assert_eq!(PlasticLaw::Gurson.tangent_source(), TangentSource::Numerical);
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TangentSource {
    /// Closed form: a few dozen operations.
    Analytic,
    /// Central differences on the return map: **twelve return maps per Gauss
    /// point**.
    Numerical,
}

/// Structural declaration a volumetric physics gives so the **global**
/// assembler ([`crate::ops::matrix::stiffness`]) can build its stiffness
/// contribution as a *computed* [`SubMatrix`] — a recipe, no eagerly
/// materialised values — and scatter it straight into the global CSR.
///
/// Every member is an argument
/// `SubModel::stiffness_blocks` (built for the tests) passes to
/// [`kernel::assemble_block`]: that literal path is the bit-for-bit reference of
/// the computed one. The block is square, on one support that `fespaces` gives.
///
/// ```
/// # use pyrucast::models::symmetry::MaterialSymmetry;
/// # use pyrucast::containers::matrix::Symmetry;
/// # use pyrucast::aggregate::Aggregate;
/// # use pyrucast::atoms::{ElementType, Node};
/// # use pyrucast::containers::finite_element_space::FiniteElementSpace;
/// # use pyrucast::containers::mesh::{Mesh, SubMesh};
/// # use pyrucast::containers::model::{Model, SubModel};
/// # use pyrucast::coords::Coords;
/// # use pyrucast::handle::Handle;
/// # use pyrucast::models::{MatrixKind, RelationSense, SubModelKind};
/// # use pyrucast::ops::mesh;
/// # let coords = Handle::new(Coords::new(2).unwrap());
/// # let n: Vec<Node> = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]
/// #     .iter().map(|p| Node::create_in(coords.clone(), p).unwrap()).collect();
/// # let mut sm = SubMesh::new(coords.clone(), ElementType::TRI3);
/// # sm.add_cell(&[n[0].id(), n[1].id(), n[2].id()]).unwrap();
/// # let fes = FiniteElementSpace::lagrange1(&Mesh::from_submesh(sm)).unwrap();
/// # let zone = fes.get(0).unwrap();
/// # let imposed = mesh::poi1_from_nodes(&n[..1]).unwrap();
/// # let volume = SubModel::heat_conduction(zone.clone(), MaterialSymmetry::Isotropic).unwrap();
/// # let target = pyrucast::ops::model::heat_conduction(&fes, MaterialSymmetry::Isotropic).unwrap();
/// # let support = SubModel::dirichlet(&imposed, &target, "T", RelationSense::Equality).unwrap();
/// // The **structural** declaration of a volumetric physics: enough to build
/// // a *computed* block and pour it straight into the global CSR. Each member
/// // is one argument of `assemble_block`.
/// let l = volume.matrix_layout(MatrixKind::Stiffness).unwrap();
/// assert_eq!(l.dual_vars, vec!["q".to_string()]);
/// assert_eq!(l.primal_vars, vec!["T".to_string()]);
/// // A standard Galerkin form is symmetric on its own.
/// assert_eq!(l.symmetry, Symmetry::Full);
/// # Ok::<(), pyrucast::PyrucastError>(())
/// ```
pub struct MatrixLayout {
    /// FE subspaces the element kernel integrates over. **Give a `Vec`**: a
    /// single subspace for a plain volumetric physics, or several — sharing one
    /// submesh, differing only by quadrature — for a multi-quadrature element
    /// (a shear-deformable beam, a shell). The primary (index 0) drives the cell
    /// loop and the DOF numbering; a cell kernel
    /// ([`element_stiffness`](SubModelKind::element_stiffness) and the others)
    /// receives one [`KernelCell`] per subspace, in this order. The POI1 companion
    /// of the primary's zone gives the block's row **and** column node sequence.
    pub fespaces: Vec<Handle<SubFiniteElementSpace>>,
    /// Row variable names (dual).
    pub dual_vars: Vec<String>,
    /// Column variable names (primal).
    pub primal_vars: Vec<String>,
    /// `(node_local, var)` ↔ matrix-index ordering.
    pub ordering: DofOrdering,
    /// What share of the matrix's symmetry the block carries — **declared** by
    /// the physics, believed without verification. A standard Galerkin bilinear
    /// form is [`Symmetry::Full`]; see [`Symmetry`] for what the other shares
    /// mean and who may claim them.
    pub symmetry: Symmetry,
}

/// One stiffness contribution of a sub-model, as handed to the global
/// assembler ([`crate::ops::matrix::stiffness`]).
///
/// A sub-model declares *how* each of its blocks is produced without the
/// assembler needing to know its concrete type: it just iterates
/// [`SubModelKind::contributions`] and folds each variant in. This is the seam that
/// keeps a constraint, a volumetric physics and a coupling between two meshes
/// on one uniform path — the discriminant is the variant, not a
/// per-type `match` in the assembler.
///
///
/// ```
/// # use pyrucast::models::symmetry::MaterialSymmetry;
/// # use pyrucast::aggregate::Aggregate;
/// # use pyrucast::atoms::{ElementType, Node};
/// # use pyrucast::containers::finite_element_space::FiniteElementSpace;
/// # use pyrucast::containers::mesh::{Mesh, SubMesh};
/// # use pyrucast::containers::model::{Model, SubModel};
/// # use pyrucast::coords::Coords;
/// # use pyrucast::handle::Handle;
/// # use pyrucast::models::{MatrixKind, RelationSense, SubModelKind};
/// # use pyrucast::ops::mesh;
/// # let coords = Handle::new(Coords::new(2).unwrap());
/// # let n: Vec<Node> = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]
/// #     .iter().map(|p| Node::create_in(coords.clone(), p).unwrap()).collect();
/// # let mut sm = SubMesh::new(coords.clone(), ElementType::TRI3);
/// # sm.add_cell(&[n[0].id(), n[1].id(), n[2].id()]).unwrap();
/// # let fes = FiniteElementSpace::lagrange1(&Mesh::from_submesh(sm)).unwrap();
/// # let zone = fes.get(0).unwrap();
/// # let imposed = mesh::poi1_from_nodes(&n[..1]).unwrap();
/// # let volume = SubModel::heat_conduction(zone.clone(), MaterialSymmetry::Isotropic).unwrap();
/// # let target = pyrucast::ops::model::heat_conduction(&fes, MaterialSymmetry::Isotropic).unwrap();
/// # let support = SubModel::dirichlet(&imposed, &target, "T", RelationSense::Equality).unwrap();
/// # use pyrucast::models::Contribution;
/// // The discriminant that puts a constraint, a volumetric physics and a
/// // coupling on one single path: the variant decides, not a per-type
/// // `match` in the assembler.
/// let c = support.as_kind().contributions(MatrixKind::Stiffness)?;
/// assert!(!c.is_empty());
/// // A support brings **literal** blocks; a volumetric physics, a computed
/// // recipe.
/// assert!(matches!(c[0], Contribution::Literal(_)));
/// assert!(matches!(
///     volume.as_kind().contributions(MatrixKind::Stiffness)?[0],
///     Contribution::Computed(_)));
/// # Ok::<(), pyrucast::PyrucastError>(())
/// ```
pub enum Contribution {
    /// A block integrated on the fly and scattered straight into the global CSR
    /// (no values materialised): the fast path of every volumetric physics. The
    /// assembler resolves the material and wraps this
    /// [`MatrixLayout`] into a computed [`SubMatrix`].
    Computed(MatrixLayout),
    /// One-or-more blocks whose values the sub-model has already filled in
    /// (the `C` / `Cᵀ` of [`Relations`](relations::Relations), …). Scattered by
    /// the literal path.
    Literal(Vec<SubMatrix>),
    /// An **off-diagonal** block coupling two distinct meshes — integrated on the
    /// fly like [`Computed`](Self::Computed), but with its rows on one mesh and
    /// its columns on another (an interface exchange law, `h(c₁ − c₂)`).
    ///
    /// Everything below this seam was already row/col-asymmetric —
    /// [`SubMatrix::computed`](crate::containers::matrix::SubMatrix::computed)
    /// takes both supports, and so do the scatter and the kernel drivers. Only
    /// [`MatrixLayout`] collapsed them into one field, which is why this is a
    /// separate layout rather than an extra field there: adding one would have
    /// touched every existing physics for a need none of them has.
    Coupling(CouplingLayout),
}

/// What a sub-model puts on the right-hand side of `Σ f_int = Σ f_ext`, its
/// [`load`](SubModelKind::load).
///
/// ```
/// # use pyrucast::models::symmetry::MaterialSymmetry;
/// # use pyrucast::aggregate::Aggregate;
/// # use pyrucast::atoms::{ElementType, Node};
/// # use pyrucast::containers::finite_element_space::FiniteElementSpace;
/// # use pyrucast::containers::mesh::{Mesh, SubMesh};
/// # use pyrucast::containers::model::SubModel;
/// # use pyrucast::coords::Coords;
/// # use pyrucast::handle::Handle;
/// # use pyrucast::models::{Load, SubModelKind};
/// # let coords = Handle::new(Coords::new(2).unwrap());
/// # let n: Vec<Node> = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]
/// #     .iter().map(|p| Node::create_in(coords.clone(), p).unwrap()).collect();
/// # let mut sm = SubMesh::new(coords.clone(), ElementType::TRI3);
/// # sm.add_cell(&[n[0].id(), n[1].id(), n[2].id()]).unwrap();
/// # let fes = FiniteElementSpace::lagrange1(&Mesh::from_submesh(sm)).unwrap();
/// # let zone = fes.get(0).unwrap();
/// // A film exchange with an ambient puts `∫ h·a_ext·N` on the right,
/// // integrated on its cells; conduction puts nothing.
/// let conduction = pyrucast::ops::model::heat_conduction(&fes, MaterialSymmetry::Isotropic)?;
/// let film = SubModel::boundary_transfer(zone.clone(), &conduction, vec!["T".into()])?;
/// assert!(matches!(film.as_kind().load(), Load::Cells));
/// let volume = SubModel::heat_conduction(zone, MaterialSymmetry::Isotropic)?;
/// assert!(matches!(volume.as_kind().load(), Load::None));
/// # Ok::<(), pyrucast::PyrucastError>(())
/// ```
pub enum Load {
    /// Nothing: the whole term is a response to the unknowns, on the left.
    None,
    /// A given density integrated cell by cell on the sub-model's
    /// [`fespace`](SubModelKind::fespace), by
    /// [`external_force_element`](SubModelKind::external_force_element), into
    /// its [`dual_vars`](SubModelKind::dual_vars).
    Cells,
    /// A field the sub-model has filled in itself — the `−g` of a contact.
    Literal(NodeField),
}

/// One sub-model's declaration of a term of the residual — the nodal twin of
/// [`Contribution`], and the same idea: a **recipe**, never an assembled
/// container. [`crate::ops::node_field::internal_forces()`] consumes it exactly as
/// [`crate::ops::matrix::assemble_kind`] consumes a `Contribution` — they
/// resolve what the term reads, run the machinery, and gather the result.
///
/// That split is what keeps the declaration total: a sub-model that resolves
/// nothing cannot fail, and the one `Result` of the whole path sits on the
/// operator, where a caller can act on it.
///
/// ```
/// # use pyrucast::models::symmetry::MaterialSymmetry;
/// # use pyrucast::aggregate::Aggregate;
/// # use pyrucast::atoms::{ElementType, Node};
/// # use pyrucast::containers::finite_element_space::FiniteElementSpace;
/// # use pyrucast::containers::mesh::{Mesh, SubMesh};
/// # use pyrucast::containers::model::SubModel;
/// # use pyrucast::coords::Coords;
/// # use pyrucast::handle::Handle;
/// # use pyrucast::models::{ResidualContribution, SubModelKind};
/// # let coords = Handle::new(Coords::new(2).unwrap());
/// # let n: Vec<Node> = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]
/// #     .iter().map(|p| Node::create_in(coords.clone(), p).unwrap()).collect();
/// # let mut sm = SubMesh::new(coords.clone(), ElementType::TRI3);
/// # sm.add_cell(&[n[0].id(), n[1].id(), n[2].id()]).unwrap();
/// # let fes = FiniteElementSpace::lagrange1(&Mesh::from_submesh(sm)).unwrap();
/// # let zone = fes.get(0).unwrap();
/// # let volume = SubModel::heat_conduction(zone, MaterialSymmetry::Isotropic).unwrap();
/// // A physics that integrates a law declares a computed recipe, on its own
/// // layout — never the field, which the operator produces.
/// let declare = volume.as_kind().internal_force_contribution();
/// assert!(matches!(declare[..], [ResidualContribution::Computed(_)]));
/// ```
pub enum ResidualContribution {
    /// A term integrated on the fly and scattered to the nodes: the fast path
    /// of every physics whose term is an integral. The layout is the sub-model's
    /// own (its stiffness layout for `∫ Bᵀ σ`), and the per-cell kernel is
    /// [`SubModelKind::internal_force_element`].
    Computed(MatrixLayout),
    /// The terms of a sub-model with [`SubModelKind::relations`]: apply them
    /// to the current solution. On the internal side that is the force `Cᵀ λ`, the
    /// opposite of the reaction, spread over the constrained nodes — term `k`
    /// carrying `aₖ·λ` into the
    /// dual row of its own variable — plus `C·u` on the constraint's own row.
    ///
    /// It is a variant rather than a field because the declaration is total:
    /// a sub-model that has not seen the solution cannot have filled a field
    /// with it.
    Relations,
}

/// Structural declaration of an **inter-mesh** block: rows integrated on one
/// mesh, columns on another, paired cell by cell.
///
/// The two sides must be **conforming** — same element type, same cell count,
/// cell `i` of one facing cell `i` of the other. That is checked when the block
/// is built, and reported rather than approximated: a non-matching interface is
/// a meshing problem, not something an assembler should paper over.
// ANCHOR: coupling_layout
///
/// ```
/// # use pyrucast::models::symmetry::MaterialSymmetry;
/// # use pyrucast::containers::matrix::Symmetry;
/// # use pyrucast::aggregate::Aggregate;
/// # use pyrucast::atoms::{ElementType, Node};
/// # use pyrucast::containers::finite_element_space::FiniteElementSpace;
/// # use pyrucast::containers::mesh::{Mesh, SubMesh};
/// # use pyrucast::containers::model::{Model, SubModel};
/// # use pyrucast::coords::Coords;
/// # use pyrucast::handle::Handle;
/// # use pyrucast::models::{MatrixKind, RelationSense, SubModelKind};
/// # use pyrucast::ops::mesh;
/// # let coords = Handle::new(Coords::new(2).unwrap());
/// # let n: Vec<Node> = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]
/// #     .iter().map(|p| Node::create_in(coords.clone(), p).unwrap()).collect();
/// # let mut sm = SubMesh::new(coords.clone(), ElementType::TRI3);
/// # sm.add_cell(&[n[0].id(), n[1].id(), n[2].id()]).unwrap();
/// # let fes = FiniteElementSpace::lagrange1(&Mesh::from_submesh(sm)).unwrap();
/// # let zone = fes.get(0).unwrap();
/// # let imposed = mesh::poi1_from_nodes(&n[..1]).unwrap();
/// # let volume = SubModel::heat_conduction(zone.clone(), MaterialSymmetry::Isotropic).unwrap();
/// # let target = pyrucast::ops::model::heat_conduction(&fes, MaterialSymmetry::Isotropic).unwrap();
/// # let support = SubModel::dirichlet(&imposed, &target, "T", RelationSense::Equality).unwrap();
/// # use pyrucast::containers::matrix::DofOrdering;
/// # use pyrucast::models::CouplingLayout;
/// // What an **interface** law describes: row *and* column subspaces, on
/// // two facing meshes, where a [`MatrixLayout`] holds on a single
/// // support. Conformity is checked when the block is built, and
/// // **reported** rather than approximated: an interface that does not
/// // match is a meshing problem.
/// let l = CouplingLayout {
///     fespaces: vec![zone.clone()],
///     col_fespaces: vec![zone.clone()],
///     dual_vars: vec!["q".into()],
///     primal_vars: vec!["T".into()],
///     ordering: DofOrdering::NodesThenVars,
///     // An inter-mesh block is never symmetric alone; a real exchange law
///     // declares its two off-diagonal blocks a `Half` pair instead.
///     symmetry: Symmetry::None,
/// };
/// assert_eq!(l.fespaces.len(), l.col_fespaces.len());
/// # Ok::<(), pyrucast::PyrucastError>(())
/// ```
pub struct CouplingLayout {
    /// FE subspaces carrying the **rows** (the primary drives the cell loop, and
    /// the POI1 companion of its zone gives the row node sequence).
    pub fespaces: Vec<Handle<SubFiniteElementSpace>>,
    /// FE subspaces carrying the **columns**, on the facing mesh; the POI1
    /// companion of the primary's zone gives the column node sequence.
    pub col_fespaces: Vec<Handle<SubFiniteElementSpace>>,
    /// Row variable names (dual).
    pub dual_vars: Vec<String>,
    /// Column variable names (primal).
    pub primal_vars: Vec<String>,
    /// `(node_local, var)` ↔ matrix-index ordering.
    pub ordering: DofOrdering,
    /// What share of the matrix's symmetry the block carries. An inter-mesh
    /// block is never symmetric alone — its rows and columns live on facing
    /// meshes — so an exchange law declares its two off-diagonal blocks a
    /// [`Symmetry::Half`] pair, exactly as a constraint declares `C` and `Cᵀ`.
    pub symmetry: Symmetry,
}
// ANCHOR_END: coupling_layout

/// The **nature** of a physics — its coarse classification, orthogonal to the
/// capabilities ([`SubModelKind::fespace`], [`SubModelKind::relations`]). It
/// answers "which field of physics" where the capabilities answer "cells or
/// relations".
///
/// A physics declares a **set** of natures (usually one): a plain physics is
/// single-natured, a coupled one (a fluid-structure wall, a radiation)
/// spans several, and a block that belongs to none is left **untagged** (an empty
/// set — the "nothing" case for hand-built / other matrices). [`Other`](Self::Other)
/// is the explicit odd-one-out nature, for a block one *wants* classified as
/// "other" rather than merely untagged.
///
/// A single nature is fully determined by the
/// [`SubModel`] variant, so
/// [`SubModelKind::physics`] returns a per-physics **constant** slice (like
/// [`label`](SubModelKind::label)) rather than a stored field. The set travels
/// with each assembled block onto the [`SubMatrix`], and feeds the
/// [`Model::filter`](crate::containers::model::Model::filter) /
/// [`Matrix::filter`](crate::containers::matrix::Matrix::filter) selectors
/// (which match by **containment**).
///
/// ```
/// # use pyrucast::models::Physics;
/// // A sub-model's nature travels with every assembled block: it is what
/// // `Model::filter` and `Matrix::filter` read.
/// assert_eq!(Physics::ALL.len(), 8);
/// // Diffusion and thermal are **distinct** despite their common Laplacian:
/// // a coupled problem must be able to select one without the other.
/// assert_ne!(Physics::Diffusion, Physics::Thermal);
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Physics {
    /// Solid mechanics — elasticity, plasticity, damage, bars, beams, frames.
    Mechanical,
    /// Heat transfer — conduction, and radiation alongside
    /// [`Radiation`](Self::Radiation).
    Thermal,
    /// A Lagrange constraint — Dirichlet, MPC, embedded, mean value, contact.
    Constraint,
    /// "Other / nothing" — a nature for a block that fits none of the above but is
    /// still explicitly classified (as opposed to simply untagged).
    Other,
    /// Mass transport — Fickian diffusion and its interface laws. Distinct from
    /// [`Thermal`](Self::Thermal) despite sharing the Laplacian: the variables
    /// are a concentration and a mass flux, not a temperature and a heat flux,
    /// and a coupled problem must be able to select one without the other.
    Diffusion,
    /// Radiative exchange. Carried **in addition to**
    /// [`Thermal`](Self::Thermal) by a radiation sub-model — so it stays part of
    /// a thermal assembly, while `filter("radiation")` isolates the non-linear
    /// boundary term on its own.
    Radiation,
    /// Unilateral contact between bodies. Carried **in addition to**
    /// [`Constraint`](Self::Constraint) and [`Mechanical`](Self::Mechanical)
    /// by a contact sub-model — so it stays part of the constraints, while
    /// `filter("contact")` isolates the contacts on their own.
    Contact,
    /// Acoustics — the pressure and displacement potential of a fluid at
    /// rest. Distinct from [`Mechanical`](Self::Mechanical): a coupled
    /// fluid–structure problem must be able to select the cavity without the
    /// structure.
    Acoustic,
}

impl Physics {
    /// The lowercase name of this nature (the inverse of
    /// [`from_name`](crate::named::Named::from_name)).
    ///
    /// ```
    /// # use pyrucast::models::Physics;
    /// # use pyrucast::named::Named;
    /// // Exact inverse of `from_name`, for the eight natures.
    /// assert!(Physics::ALL.iter().all(|p| Physics::from_name(p.name()) == Some(*p)));
    /// ```
    pub fn name(self) -> &'static str {
        match self {
            Self::Mechanical => "mechanical",
            Self::Thermal => "thermal",
            Self::Constraint => "constraint",
            Self::Other => "other",
            Self::Diffusion => "diffusion",
            Self::Radiation => "radiation",
            Self::Contact => "contact",
            Self::Acoustic => "acoustic",
        }
    }

    /// Every nature, in declaration order — the single source for the tag list
    /// quoted in the `filter` error messages, so a new nature cannot be added
    /// without the messages following.
    ///
    /// ```
    /// # use pyrucast::models::Physics;
    /// // The single source of the list quoted by the `filter` messages: a
    /// // nature cannot be added without the messages following.
    /// assert!(Physics::ALL.contains(&Physics::Radiation));
    /// ```
    pub const ALL: [Physics; 8] = [
        Self::Mechanical,
        Self::Thermal,
        Self::Constraint,
        Self::Other,
        Self::Diffusion,
        Self::Radiation,
        Self::Contact,
        Self::Acoustic,
    ];
}

impl crate::named::Named for Physics {
    const LABEL: &'static str = "physics";
    const VALUES: &'static [Self] = &Self::ALL;

    fn name(self) -> &'static str {
        Physics::name(self)
    }
}

impl std::fmt::Display for Physics {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}

/// The behaviour contract of one physics, co-located with its data struct.
///
/// Generic code calls these through
/// [`SubModel::as_kind`](crate::containers::model::SubModel::as_kind);
/// the [`SubModel`] enum itself carries
/// no logic. Most methods have sensible defaults so a physics overrides
/// only what is specific to it (a plain physics on cells typically implements
/// `primal_vars`, `dual_vars`, `physics`, `fespace`, `laid_on`,
/// `material_components`, `matrices`, the cell kernel of each of its matrices,
/// `label` and `render`).
///
/// The cell kernels ([`element_stiffness`](Self::element_stiffness) and the
/// others) are provided and error by default, naming the physics: a physics
/// may integrate without producing a matrix of a given kind — or any matrix
/// at all, as a distributed load does.
///
/// ```
/// # use pyrucast::models::symmetry::MaterialSymmetry;
/// # use pyrucast::aggregate::Aggregate;
/// # use pyrucast::atoms::{ElementType, Node};
/// # use pyrucast::containers::finite_element_space::FiniteElementSpace;
/// # use pyrucast::containers::mesh::{Mesh, SubMesh};
/// # use pyrucast::containers::model::{Model, SubModel};
/// # use pyrucast::coords::Coords;
/// # use pyrucast::handle::Handle;
/// # use pyrucast::models::{MatrixKind, RelationSense, SubModelKind};
/// # use pyrucast::ops::mesh;
/// # let coords = Handle::new(Coords::new(2).unwrap());
/// # let n: Vec<Node> = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]
/// #     .iter().map(|p| Node::create_in(coords.clone(), p).unwrap()).collect();
/// # let mut sm = SubMesh::new(coords.clone(), ElementType::TRI3);
/// # sm.add_cell(&[n[0].id(), n[1].id(), n[2].id()]).unwrap();
/// # let fes = FiniteElementSpace::lagrange1(&Mesh::from_submesh(sm)).unwrap();
/// # let zone = fes.get(0).unwrap();
/// # let imposed = mesh::poi1_from_nodes(&n[..1]).unwrap();
/// # let volume = SubModel::heat_conduction(zone.clone(), MaterialSymmetry::Isotropic).unwrap();
/// # let target = pyrucast::ops::model::heat_conduction(&fes, MaterialSymmetry::Isotropic).unwrap();
/// # let support = SubModel::dirichlet(&imposed, &target, "T", RelationSense::Equality).unwrap();
/// // The base contract, with defaults wherever possible: a physics writes
/// // only what is its own. **All** of the model layer goes through it,
/// // `as_kind` being the single `match`.
/// let k = volume.as_kind();
/// assert_eq!(k.primal_vars(), vec!["T".to_string()]);
/// assert!(k.fespace().is_some());   // it integrates on cells
/// assert!(k.relations().is_none());
/// // And the other way round for a support: no cells, relations instead.
/// assert!(support.as_kind().fespace().is_none());
/// assert!(support.as_kind().relations().is_some());
/// # Ok::<(), pyrucast::PyrucastError>(())
/// ```
pub trait SubModelKind: Sync {
    /// Primal variable names introduced by this physics (column labels).
    fn primal_vars(&self) -> Vec<String>;

    /// Dual variable names introduced by this physics (row labels).
    fn dual_vars(&self) -> Vec<String>;

    /// This physics' set of [`Physics`] natures — a per-variant **constant**
    /// slice, the classification counterpart of [`label`](Self::label). A plain
    /// physics returns a single-element slice; a coupled physics returns several.
    /// Required so every physics declares its nature(s) explicitly at its
    /// definition site. Matched by containment in the `filter` selectors.
    fn physics(&self) -> &'static [Physics];

    /// The FE subspace this sub-model integrates on, cell by cell, and on which
    /// it reads its material; `None` for a sub-model with no cells to integrate
    /// ([`Relations`](relations::Relations), [`Contact`](contact::Contact)).
    /// This is the seam the assembler, the material builders and
    /// [`crate::ops::element_field::behavior`] use — they never assume every
    /// sub-model reads material or integrates a behaviour.
    fn fespace(&self) -> Option<&Handle<SubFiniteElementSpace>>;

    /// The second subspace of a physics between two sides, whose cell `i` faces
    /// cell `i` of [`fespace`](Self::fespace); `None` (default) for any other.
    fn facing(&self) -> Option<&Handle<SubFiniteElementSpace>> {
        None
    }

    /// The same physics, with the same settings, on `fespace`: part of the cells of
    /// its own subspace, in the same order, under the same finite-element
    /// definition. It is what [`restrict`](fn@crate::ops::model::restrict) cuts a
    /// model down with. What a physics holds per cell stays for each of its own
    /// cells that `SubMesh::cells_in` finds in `fespace`: searched that way round,
    /// a cell listed twice keeps what each of its two places holds. `facing` holds
    /// the cells facing those of `fespace`, for a physics that has a
    /// [`facing`](Self::facing) side. `None` where [`fespace`](Self::fespace) is
    /// `None`. Required, so that no physics can be forgotten.
    fn laid_on(
        &self,
        fespace: Handle<SubFiniteElementSpace>,
        facing: Option<Handle<SubFiniteElementSpace>>,
    ) -> Option<SubModel>;

    /// The linear relations this sub-model imposes through Lagrange
    /// multipliers, or `None` (default) for a sub-model that imposes none
    /// (every plain volumetric physics). [`Relations`](relations::Relations)
    /// returns itself, a [`Contact`](contact::Contact) the relations it holds.
    ///
    /// The relations decide the rest: their blocks are the sub-model's
    /// stiffness ([`contributions`](Self::contributions)), their tangent is
    /// that stiffness ([`tangent_is_stiffness`](Self::tangent_is_stiffness)),
    /// and the residual applies them to the solution
    /// ([`internal_force_contribution`](Self::internal_force_contribution)).
    fn relations(&self) -> Option<&relations::Relations> {
        None
    }

    /// Borrow this sub-model as a [`BehaviorSubModel`] capability, or `None` (default)
    /// if it integrates no constitutive law. A physics with a law overrides this
    /// to return `Some(self)`.
    ///
    /// Apart from [`fespace`](Self::fespace): a physics may say *I integrate
    /// on a subspace, with material* without claiming *and I have a law* — a
    /// boundary transfer does.
    fn as_behavior(&self) -> Option<&dyn BehaviorRules> {
        None
    }

    /// Material component names this physics requires, empty if it requires none.
    /// Default: empty.
    ///
    /// **Owned**, not `&'static`: a physics whose variables are given by the
    /// caller derives its coefficient names from them — a transfer law wants one
    /// `h_<variable>` per transferred quantity, which no static table can hold.
    /// The DOF names ([`primal_vars`](Self::primal_vars)) had always been owned for
    /// the same reason; this closes the asymmetry. It is read once per sub-model
    /// when the material field is built, so the allocation is not on any hot
    /// path. Most implementers hand a static list to
    /// [`owned_components`](fn@owned_components) and are done.
    fn material_components(&self) -> Vec<String> {
        Vec::new()
    }

    /// Material component names this physics **accepts but does not require**:
    /// passed through the material channel if supplied (kept by
    /// [`material_field`](fn@crate::ops::element_field::material_field)), never demanded
    /// at assembly (only the *required* components discriminate the material
    /// zone). Read by an ancillary operator — e.g. `alpha` (thermal expansion)
    /// consumed by
    /// [`crate::ops::element_field::thermal_strain`](fn@crate::ops::element_field::thermal_strain).
    /// Default: `&[]`.
    fn optional_material_components(&self) -> &'static [&'static str] {
        &[]
    }

    /// The material components the mass kernel reads, in the order it reads them
    /// (`lay.material[k]` in [`element_mass`](Self::element_mass)).
    ///
    /// Default: none, for a physics without a mass. One that lists
    /// [`MatrixKind::Mass`] in its [`matrices`](Self::matrices) declares them:
    /// assembling its mass is refused otherwise.
    fn mass_components(&self) -> Vec<String> {
        Vec::new()
    }

    /// The components of the current stress the geometric stiffness reads, in
    /// the order it reads them (`lay.state[k]` in
    /// [`element_geometric`](Self::element_geometric)); none for a physics
    /// without one.
    fn geometric_reads(&self) -> Vec<String> {
        Vec::new()
    }

    /// The stiffness of one cell — the pure, sequential kernel a physics author
    /// writes, the matrix counterpart of
    /// [`integrate_point`](BehaviorSubModel::integrate_point). Fills `ke` (row-major,
    /// node-major / variable-minor: `ke[(li*n_dual+di) * n_cols_loc + (lj*n_primal+pj)]`)
    /// from the cell geometry and the material.
    ///
    /// Each matrix kind has its own kernel, which receives exactly what it
    /// reads: [`element_mass`](Self::element_mass), [`element_geometric`](Self::element_geometric)
    /// (the current stress) and [`element_tangent`](Self::element_tangent) (the
    /// two states of the step). The assembler picks the kernel once per block,
    /// from the block's matrix kind.
    ///
    /// `cells` holds one [`KernelCell`] per FE subspace of the block's
    /// [`layout`](Self::layout), in that order: a plain volumetric physics
    /// reads `cells[0]`, a multi-quadrature element (a shell) reads each —
    /// e.g. `cells[0]` full Gauss for bending, `cells[1]` reduced for shear.
    ///
    /// `lay` is the answer of `SubModel::stiffness_layout`, resolved once
    /// for the zone: read the material by `lay.material[k]`, **never by name** —
    /// a name search inside a per-cell loop re-proves at every cell what is a
    /// property of the zone.
    ///
    /// It **never sees rayon or a lock**: the assembler drives it in parallel
    /// over all cells, and asks it only for the kinds of
    /// [`matrices`](Self::matrices). Default errors, naming the physics: a
    /// physics that declares a matrix without writing its kernel is told so at
    /// the first assembly, instead of assembling a zero block.
    fn element_stiffness(
        &self,
        _cells: &[KernelCell],
        _material: &SubElementField,
        _lay: &ElementLayout,
        _ke: &mut [f64],
    ) -> Result<()> {
        Err(no_kernel(self.label(), MatrixKind::Stiffness))
    }

    /// The mass of one cell, from the material (a density, a capacity): same
    /// `ke` layout and contract as [`element_stiffness`](Self::element_stiffness).
    fn element_mass(
        &self,
        _cells: &[KernelCell],
        _material: &SubElementField,
        _lay: &ElementLayout,
        _ke: &mut [f64],
    ) -> Result<()> {
        Err(no_kernel(self.label(), MatrixKind::Mass))
    }

    /// The geometric (initial-stress) stiffness of one cell, from the current
    /// stress — the stress of a continuum, the axial force of a bar or a beam —
    /// read by `lay.state[k]`: same `ke` layout and contract as
    /// [`element_stiffness`](Self::element_stiffness).
    fn element_geometric(
        &self,
        _cells: &[KernelCell],
        _stress: &SubElementField,
        _lay: &ElementLayout,
        _ke: &mut [f64],
    ) -> Result<()> {
        Err(no_kernel(self.label(), MatrixKind::Geometric))
    }

    /// The consistent tangent of one cell, from the two states of the step, the
    /// material and the step `dt`, read through the zone's [`ZoneLayout`] as
    /// [`tangent_point`](BehaviorSubModel::tangent_point) reads them: same `ke`
    /// layout and contract as [`element_stiffness`](Self::element_stiffness).
    // The inputs of the law at the point, as `tangent_point` takes them.
    #[allow(clippy::too_many_arguments)]
    fn element_tangent(
        &self,
        _cells: &[KernelCell],
        _lay: &ZoneLayout,
        _start: &SubElementField,
        _end: &SubElementField,
        _material: &SubElementField,
        _dt: f64,
        _ke: &mut [f64],
    ) -> Result<()> {
        Err(no_kernel(self.label(), MatrixKind::Tangent))
    }

    /// Local element **coupling** matrix of one facing cell pair — the kernel
    /// behind [`Contribution::Coupling`]. `row_cells` describes the cell on the
    /// row mesh, `col_cells` the facing cell on the column mesh; `ke` is
    /// `(row nodes × dual) × (col nodes × primal)`, same node-major layout as
    /// [`element_stiffness`](Self::element_stiffness).
    ///
    /// It is the physics' job to carry the **sign**: an exchange law contributes
    /// `+h∫NᵢNⱼ` on its two diagonal blocks and `−h∫NᵢNⱼ` off-diagonal, and since
    /// the two go through different kernels there is no factor to thread through
    /// the assembler.
    ///
    /// Only a stiffness has blocks between two meshes: an interface law adds no
    /// mass and no geometric stiffness. Default errors: only an interface
    /// couples two meshes.
    fn coupling_element(
        &self,
        _row_cells: &[KernelCell],
        _col_cells: &[KernelCell],
        _material: &SubElementField,
        _lay: &ElementLayout,
        _ke: &mut [f64],
    ) -> Result<()> {
        Err(PyrucastError::Message(format!(
            "{}: no coupling kernel — coupling_element is undefined for this physics",
            self.label()
        )))
    }

    /// This sub-model's contributions of a given [`MatrixKind`], as the global
    /// assembler consumes them. **Default**, the common rule, in this order:
    /// - a sub-model with [`relations`](Self::relations) contributes their
    ///   `C` / `Cᵀ` blocks to the stiffness, and nothing else;
    /// - a `kind` among the [`matrices`](Self::matrices) is one
    ///   [`Contribution::Computed`] block, integrated straight into the CSR on
    ///   its [`SubModel::matrix_layout`](crate::containers::model::SubModel::matrix_layout);
    /// - a `Tangent` asked of a physics that has a stiffness, but neither a
    ///   tangent kernel nor a tangent that *is* its stiffness
    ///   ([`tangent_is_stiffness`](Self::tangent_is_stiffness), which the
    ///   assembler resolves before asking), is an error: a silent zero block
    ///   would make Newton fail far from the cause;
    /// - any other kind yields nothing (a physics with no term for that kind).
    ///
    /// A sub-model whose blocks are *not* single blocks on its own subspace
    /// ([`InterfaceTransfer`](interface_transfer::InterfaceTransfer), with its
    /// two sides and their coupling) overrides **this** method — that override
    /// is the extension seam, not a special case buried in the assembler.
    fn contributions(&self, kind: MatrixKind) -> Result<Vec<Contribution>> {
        // Relations enter the stiffness only: a tangent request reaches them as
        // a stiffness one (`tangent_is_stiffness`).
        if let Some(relations) = self.relations() {
            return Ok(match kind {
                MatrixKind::Stiffness => vec![Contribution::Literal(relations.blocks())],
                _ => Vec::new(),
            });
        }
        if let Some(layout) = matrix_layout(self, kind) {
            return Ok(vec![Contribution::Computed(layout)]);
        }
        if kind == MatrixKind::Tangent && self.matrices().contains(&MatrixKind::Stiffness) {
            return Err(PyrucastError::Message(format!(
                "{}: no consistent tangent — this physics has no tangent kernel \
                 and does not declare its tangent to be its stiffness",
                self.label()
            )));
        }
        Ok(Vec::new())
    }

    /// The matrices this term computes cell by cell, each one block on its
    /// [`fespace`](Self::fespace), laid out by [`layout`](Self::layout).
    /// Default: none. A sub-model whose blocks span other subspaces
    /// ([`InterfaceTransfer`](interface_transfer::InterfaceTransfer)) describes
    /// them in [`contributions`](Self::contributions) instead.
    fn matrices(&self) -> &'static [MatrixKind] {
        &[]
    }

    /// The layout of the `kind` block, given the Galerkin one: the
    /// [`fespace`](Self::fespace), the [`dual_vars`](Self::dual_vars) in rows,
    /// the [`primal_vars`](Self::primal_vars) in columns. Default: the
    /// Galerkin layout itself. A physics whose block of one kind spans more
    /// subspaces or fewer unknowns (a shell, an acoustic fluid) adjusts it.
    fn layout(&self, _kind: MatrixKind, galerkin: MatrixLayout) -> MatrixLayout {
        galerkin
    }

    /// Whether this sub-model's consistent tangent **is** its stiffness: true of
    /// a linear physics that has no tangent kernel of its own (conduction,
    /// Fick, bars, beams, shells, boundary exchange) and of the constraints,
    /// whose relations are linear in the unknowns. A `Tangent` request then
    /// assembles this sub-model's [`Stiffness`](MatrixKind::Stiffness) — exact,
    /// not an approximation.
    ///
    /// Default: whether the sub-model has [`relations`](Self::relations). A
    /// physics with a stiffness that declares neither this nor a `Tangent`
    /// among its [`matrices`](Self::matrices) makes the tangent an **error**: a
    /// silent zero block would make Newton fail far from the cause.
    fn tangent_is_stiffness(&self) -> bool {
        // Relations are linear in the unknowns.
        self.relations().is_some()
    }

    /// Components the internal-force kernel reads from the state field, in
    /// the slot order its indices assume — the counterpart of
    /// [`BehaviorSubModel::deformation_reads`] on the `Bᵀσ` side. Default:
    /// none.
    fn internal_force_reads(&self) -> Vec<String> {
        Vec::new()
    }

    /// Local internal-force vector of one cell — the pure, sequential kernel
    /// that applies `Bᵀ` to the stress. It is the **transpose**
    /// of this physics' deformation operator `B` (the same `B` behind its
    /// [`crate::ops::element_field::deformation`](fn@crate::ops::element_field::deformation) /
    /// [`crate::ops::element_field::beam_deformation`](fn@crate::ops::element_field::beam_deformation)),
    /// so it mirrors [`BehaviorSubModel::integrate_point`]'s producer.
    ///
    /// Fills `fe` — the cell's local force vector, node-major / variable-minor
    /// (`fe[li * n_dual + di]`, `di` indexing [`dual_vars`](Self::dual_vars)) —
    /// from the cell geometry and the `stress` (the [`BehaviorSubModel::integrate_point`]
    /// output) borrowed in place. `cells` holds one [`KernelCell`] per FE subspace
    /// of the stiffness [`layout`](Self::layout), in that order.
    ///
    /// Default: errors — only a physics whose stiffness is among its
    /// [`matrices`](Self::matrices) is asked, and each of them writes its own.
    fn internal_force_element(
        &self,
        _cells: &[KernelCell],
        _stress: &SubElementField,
        _lay: &[usize],
        _material: &SubElementField,
        _mat: &[usize],
        _fe: &mut [f64],
    ) -> Result<()> {
        Err(PyrucastError::Message(format!(
            "{}: no internal-force kernel",
            self.label()
        )))
    }

    /// What this term applies its `Bᵀ` to, at the points of `subfespace` — read
    /// when the sub-model has no constitutive law to produce a state.
    ///
    /// **Default**: the primal itself, interpolated there. That is what a
    /// boundary transfer reads — its `∫ h·a·N` needs `a`, not a stress. An
    /// interface reads a **jump** across two conforming sides, which is neither
    /// a state nor a single interpolation, and overrides this.
    ///
    /// The seam exists because the operator cannot guess: it knows how to
    /// resolve a state from a behaviour, and how to interpolate a primal, but
    /// what a term reads is the term's own business.
    ///
    /// ```
    /// # use pyrucast::models::symmetry::MaterialSymmetry;
    /// # use pyrucast::aggregate::Aggregate;
    /// # use pyrucast::atoms::{ElementType, Node};
    /// # use pyrucast::containers::field::SubField;
    /// # use pyrucast::containers::finite_element_space::FiniteElementSpace;
    /// # use pyrucast::containers::mesh::{Mesh, SubMesh};
    /// # use pyrucast::containers::model::SubModel;
    /// # use pyrucast::containers::node_field::NodeField;
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # use pyrucast::models::{Physics, SubModelKind};
    /// # use pyrucast::ops::mesh;
    /// # let coords = Handle::new(Coords::new(2).unwrap());
    /// # let n: Vec<Node> = [[0.0, 0.0], [1.0, 0.0]]
    /// #     .iter().map(|p| Node::create_in(coords.clone(), p).unwrap()).collect();
    /// # let mut sm = SubMesh::new(coords.clone(), ElementType::SEG2);
    /// # sm.add_cell(&[n[0].id(), n[1].id()]).unwrap();
    /// # let fes = FiniteElementSpace::lagrange1(&Mesh::from_submesh(sm))?;
    /// # let zone = fes.get(0)?;
    /// # let support = mesh::poi1_from_nodes(&n)?;
    /// # let mut u = NodeField::from_submesh(&support.get(0)?, vec!["T".into()])?;
    /// # u.get(0)?.write().set_uniform("T", 3.0)?;
    /// # let conduction = pyrucast::ops::model::heat_conduction(&fes, MaterialSymmetry::Isotropic)?;
    /// # let boundary = SubModel::boundary_transfer(
    /// #     zone.clone(), &conduction, vec!["T".into()])?;
    /// // A boundary transfer reads the primal at the points, not a state: its
    /// // value there is the field's, interpolated.
    /// let lu = boundary.as_kind().residual_input(&zone, &u)?;
    /// assert_eq!(lu.read().components(), &["T".to_string()]);
    /// # Ok::<(), pyrucast::PyrucastError>(())
    /// ```
    fn residual_input(
        &self,
        subfespace: &Handle<SubFiniteElementSpace>,
        solution: &NodeField,
    ) -> Result<Handle<SubElementField>> {
        let mut one = crate::containers::finite_element_space::FiniteElementSpace::empty();
        one.add_sub(subfespace.clone())?;
        crate::ops::element_field::interp_to_gauss(solution, &one)?.get(0)
    }

    /// This sub-model's contributions to the **internal** side of the balance
    /// `Σ f_int = Σ f_ext` — empty when it has no term there.
    ///
    /// The nodal twin of [`contributions`](Self::contributions), and it works
    /// the same way: a sub-model declares a **recipe**, never an assembled
    /// container. [`crate::ops::node_field::internal_forces()`] resolves the
    /// state zone, drives the kernel and gathers the field, exactly as
    /// [`crate::ops::matrix::assemble_kind`] resolves the material, drives the
    /// block and gathers the matrix. Nothing here can fail, because nothing
    /// here is resolved.
    ///
    /// With [`load`](Self::load)
    /// the pair yields `r` itself, where `contributions` yields the blocks of
    /// `∂r/∂u`. The residual is the gap between the two sums, so **no physics
    /// ever writes a sign**: an author places their term on one side of the
    /// equals sign or the other, which is a question of physics, and the single
    /// subtraction lives in the caller.
    ///
    /// **Default**: [`ResidualContribution::Relations`] for a sub-model with
    /// [`relations`](Self::relations); otherwise one
    /// [`ResidualContribution::Computed`] on the stiffness layout for a
    /// sub-model that integrates a law — the `∫ Bᵀ σ` whose kernel is
    /// [`internal_force_element`](Self::internal_force_element).
    ///
    /// ```
    /// # use pyrucast::models::symmetry::MaterialSymmetry;
    /// # use pyrucast::aggregate::Aggregate;
    /// # use pyrucast::atoms::{ElementType, Node};
    /// # use pyrucast::containers::finite_element_space::FiniteElementSpace;
    /// # use pyrucast::containers::mesh::{Mesh, SubMesh};
    /// # use pyrucast::containers::model::SubModel;
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # use pyrucast::models::{RelationSense, ResidualContribution, SubModelKind};
    /// # use pyrucast::ops::mesh;
    /// # let coords = Handle::new(Coords::new(2).unwrap());
    /// # let n: Vec<Node> = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]
    /// #     .iter().map(|p| Node::create_in(coords.clone(), p).unwrap()).collect();
    /// # let mut sm = SubMesh::new(coords.clone(), ElementType::TRI3);
    /// # sm.add_cell(&[n[0].id(), n[1].id(), n[2].id()]).unwrap();
    /// # let fes = FiniteElementSpace::lagrange1(&Mesh::from_submesh(sm)).unwrap();
    /// # let zone = fes.get(0).unwrap();
    /// # let imposed = mesh::poi1_from_nodes(&n[..1]).unwrap();
    /// # let target = pyrucast::ops::model::heat_conduction(&fes, MaterialSymmetry::Isotropic).unwrap();
    /// # let support = SubModel::dirichlet(&imposed, &target, "T", RelationSense::Equality).unwrap();
    /// # let volume = SubModel::heat_conduction(zone, MaterialSymmetry::Isotropic).unwrap();
    /// // A volumetric physics declares its integral; a support declares its
    /// // relations, from which the operator draws the reaction.
    /// assert!(matches!(volume.as_kind().internal_force_contribution()[..],
    ///                  [ResidualContribution::Computed(_)]));
    /// assert!(matches!(support.as_kind().internal_force_contribution()[..],
    ///                  [ResidualContribution::Relations]));
    /// ```
    fn internal_force_contribution(&self) -> Vec<ResidualContribution> {
        if self.relations().is_some() {
            return vec![ResidualContribution::Relations];
        }
        match matrix_layout(self, MatrixKind::Stiffness) {
            Some(layout) => vec![ResidualContribution::Computed(layout)],
            None => Vec::new(),
        }
    }

    /// Local **external** force vector of one cell — the per-cell kernel of an
    /// integrated given term, `∫ N φ dΩ`. The counterpart of
    /// [`internal_force_element`](Self::internal_force_element) on the other
    /// side of the equals sign, and it reads the **material**, where the given
    /// density lives, rather than a state.
    ///
    /// Fills `fe` node-major / variable-minor, like its twin. Default errors:
    /// only a physics whose [`load`](Self::load) is [`Load::Cells`] ever
    /// reaches it.
    fn external_force_element(
        &self,
        _cells: &[KernelCell],
        _material: &SubElementField,
        _lay: &ElementLayout,
        _fe: &mut [f64],
    ) -> Result<()> {
        Err(PyrucastError::Message(format!(
            "{}: no external kernel — external_force_element is undefined for this physics",
            self.label()
        )))
    }

    /// What this sub-model puts on the **external** side of
    /// `Σ f_int = Σ f_ext` — the given data of its terms, on the right of the
    /// equals sign.
    ///
    /// **Default**: [`Load::None`]. A physics whose term is entirely a response
    /// to `u` (elasticity, conduction, a bar) has none; the ambient of a
    /// boundary transfer and a distributed flux load integrate theirs on their
    /// cells ([`Load::Cells`]); a contact fills its `−g` in itself
    /// ([`Load::Literal`]).
    ///
    /// ```
    /// # use pyrucast::models::symmetry::MaterialSymmetry;
    /// # use pyrucast::aggregate::Aggregate;
    /// # use pyrucast::atoms::{ElementType, Node};
    /// # use pyrucast::containers::finite_element_space::FiniteElementSpace;
    /// # use pyrucast::containers::mesh::{Mesh, SubMesh};
    /// # use pyrucast::containers::model::SubModel;
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # use pyrucast::models::{Load, SubModelKind};
    /// # let coords = Handle::new(Coords::new(2).unwrap());
    /// # let n: Vec<Node> = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]
    /// #     .iter().map(|p| Node::create_in(coords.clone(), p).unwrap()).collect();
    /// # let mut sm = SubMesh::new(coords.clone(), ElementType::TRI3);
    /// # sm.add_cell(&[n[0].id(), n[1].id(), n[2].id()]).unwrap();
    /// # let fes = FiniteElementSpace::lagrange1(&Mesh::from_submesh(sm)).unwrap();
    /// # let zone = fes.get(0).unwrap();
    /// # let volume = SubModel::heat_conduction(zone, MaterialSymmetry::Isotropic).unwrap();
    /// // Conduction only responds to `u`: nothing on the right of the equals sign.
    /// assert!(matches!(volume.as_kind().load(), Load::None));
    /// ```
    fn load(&self) -> Load {
        Load::None
    }

    /// Short type label, e.g. `"HeatConduction"` (used by `Debug`, `Display`
    /// and the dump).
    fn label(&self) -> &'static str;

    /// What the one-line summary writes between parentheses after the
    /// [`label`](Self::label): the choices that tell two sub-models of one
    /// physics apart — a kinematics, a symmetry, a beam model. Default:
    /// nothing. The `Display` and the [`Dump`](crate::dump::Dump) of
    /// [`SubModel`] write the rest, the
    /// same for every physics.
    fn detail(&self) -> String {
        String::new()
    }
}

/// The sense of a constraint relation: an **equality** (the default, always
/// enforced) or a **unilateral inequality** solved by the active-set operator
/// [`solver::solve`](crate::ops::solver::solve).
///
/// The KKT conditions follow the sign convention of the existing Lagrange
/// blocks (`Cᵀ·λ` is *added* to the target's dual row):
///
/// - [`GreaterEqual`](Self::GreaterEqual): `C·u ≥ g`, `λ ≤ 0`, `λ·(C·u − g) = 0`;
/// - [`LessEqual`](Self::LessEqual): `C·u ≤ g`, `λ ≥ 0`, `λ·(C·u − g) = 0`.
///
/// ```
/// # use pyrucast::models::symmetry::MaterialSymmetry;
/// # use pyrucast::aggregate::Aggregate;
/// # use pyrucast::atoms::{ElementType, Node};
/// # use pyrucast::containers::finite_element_space::FiniteElementSpace;
/// # use pyrucast::containers::mesh::{Mesh, SubMesh};
/// # use pyrucast::containers::model::{Model, SubModel};
/// # use pyrucast::coords::Coords;
/// # use pyrucast::handle::Handle;
/// # use pyrucast::models::{MatrixKind, RelationSense, SubModelKind};
/// # use pyrucast::ops::mesh;
/// # let coords = Handle::new(Coords::new(2).unwrap());
/// # let n: Vec<Node> = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]
/// #     .iter().map(|p| Node::create_in(coords.clone(), p).unwrap()).collect();
/// # let mut sm = SubMesh::new(coords.clone(), ElementType::TRI3);
/// # sm.add_cell(&[n[0].id(), n[1].id(), n[2].id()]).unwrap();
/// # let fes = FiniteElementSpace::lagrange1(&Mesh::from_submesh(sm)).unwrap();
/// # let zone = fes.get(0).unwrap();
/// # let imposed = mesh::poi1_from_nodes(&n[..1]).unwrap();
/// # let volume = SubModel::heat_conduction(zone.clone(), MaterialSymmetry::Isotropic).unwrap();
/// # let target = pyrucast::ops::model::heat_conduction(&fes, MaterialSymmetry::Isotropic).unwrap();
/// # let support = SubModel::dirichlet(&imposed, &target, "T", RelationSense::Equality).unwrap();
/// // Equality, or inequality — what moves the constraint from the direct
/// // solver to the active set. The Python face takes the sense by its name,
/// // `"="` (the default), `">="` or `"<="`, and reads `≥` and `≤` as well.
/// # use pyrucast::named::Named;
/// assert_eq!(RelationSense::default(), RelationSense::Equality);
/// assert_eq!(RelationSense::parse(">=")?, RelationSense::GreaterEqual);
/// assert_eq!(RelationSense::parse("≤")?, RelationSense::LessEqual);
/// assert!(RelationSense::parse("≠").is_err());
/// # Ok::<(), pyrucast::PyrucastError>(())
/// ```
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum RelationSense {
    /// `Σₖ aₖ·uₖ = g` — always enforced (both solve paths).
    #[default]
    Equality,
    /// `Σₖ aₖ·uₖ ≥ g` — enforced only while active (multiplier `λ ≤ 0`, so
    /// that the reaction `−λ` pushes).
    GreaterEqual,
    /// `Σₖ aₖ·uₖ ≤ g` — enforced only while active (multiplier `λ ≥ 0`, so
    /// that the reaction `−λ` pushes).
    LessEqual,
}

impl Named for RelationSense {
    const LABEL: &'static str = "relation sense";
    const VALUES: &'static [Self] = &[
        RelationSense::Equality,
        RelationSense::GreaterEqual,
        RelationSense::LessEqual,
    ];

    fn name(self) -> &'static str {
        match self {
            RelationSense::Equality => "=",
            RelationSense::GreaterEqual => ">=",
            RelationSense::LessEqual => "<=",
        }
    }

    // The doubled equality of programming languages, and the mathematical
    // symbols.
    fn aliases() -> &'static [(&'static str, Self)] {
        &[
            ("==", RelationSense::Equality),
            ("≥", RelationSense::GreaterEqual),
            ("≤", RelationSense::LessEqual),
        ]
    }
}

impl std::fmt::Display for RelationSense {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}

/// The primal every constraint relation owns: its Lagrange multiplier, on a
/// node of its own, whose solved value is the opposite of the reaction.
///
/// One name for every constraint: once in the matrix, a relation is a
/// relation, whatever built it. Two relations never meet on one degree of
/// freedom since each has its own multiplier node.
///
/// ```
/// assert_eq!(pyrucast::models::MULTIPLIER, "lambda");
/// ```
pub const MULTIPLIER: &str = "lambda";

/// The dual every constraint relation owns: its equation row, and the slot,
/// on the relation's multiplier node, where the user writes its right-hand
/// side `g` in the load field — see
/// [`SubModel::constraint_rhs`](crate::containers::model::SubModel::constraint_rhs).
///
/// ```
/// assert_eq!(pyrucast::models::IMPOSED, "imposed");
/// ```
pub const IMPOSED: &str = "imposed";

/// A static component list in the owned form [`SubModelKind::material_components`]
/// returns — the one line every physics whose contract is fixed needs.
///
/// ```
/// # use pyrucast::models::symmetry::MaterialSymmetry;
/// # use pyrucast::aggregate::Aggregate;
/// # use pyrucast::atoms::{ElementType, Node};
/// # use pyrucast::containers::finite_element_space::FiniteElementSpace;
/// # use pyrucast::containers::mesh::{Mesh, SubMesh};
/// # use pyrucast::containers::model::{Model, SubModel};
/// # use pyrucast::coords::Coords;
/// # use pyrucast::handle::Handle;
/// # use pyrucast::models::{MatrixKind, RelationSense, SubModelKind};
/// # use pyrucast::ops::mesh;
/// # let coords = Handle::new(Coords::new(2).unwrap());
/// # let n: Vec<Node> = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]
/// #     .iter().map(|p| Node::create_in(coords.clone(), p).unwrap()).collect();
/// # let mut sm = SubMesh::new(coords.clone(), ElementType::TRI3);
/// # sm.add_cell(&[n[0].id(), n[1].id(), n[2].id()]).unwrap();
/// # let fes = FiniteElementSpace::lagrange1(&Mesh::from_submesh(sm)).unwrap();
/// # let zone = fes.get(0).unwrap();
/// # let imposed = mesh::poi1_from_nodes(&n[..1]).unwrap();
/// # let volume = SubModel::heat_conduction(zone.clone(), MaterialSymmetry::Isotropic).unwrap();
/// # let target = pyrucast::ops::model::heat_conduction(&fes, MaterialSymmetry::Isotropic).unwrap();
/// # let support = SubModel::dirichlet(&imposed, &target, "T", RelationSense::Equality).unwrap();
/// # use pyrucast::models::owned_components;
/// // The shortcut every physics uses to hand back its material contract
/// // without retyping it.
/// assert_eq!(owned_components(&["E", "nu"]),
///            vec!["E".to_string(), "nu".to_string()]);
/// # Ok::<(), pyrucast::PyrucastError>(())
/// ```
pub fn owned_components(names: &[&str]) -> Vec<String> {
    names.iter().map(|s| s.to_string()).collect()
}

/// Where a physics' components sit in the rows its kernel is handed.
///
/// A constitutive kernel runs once per Gauss point — some tens of millions of
/// times in a non-linear solve — so it reads by **index**, never by name: a name
/// lookup is a string comparison that re-proves at every point what is a
/// property of the zone. This table is that proof, done once, before the
/// parallel region: it translates the canonical order a physics declares
/// ([`BehaviorSubModel::deformation_reads`], [`BehaviorSubModel::state_reads`],
/// [`SubModelKind::material_components`]) into positions in the actual fields.
///
/// Resolving rather than assuming also makes the convention **checked**: a field
/// built by hand, in another order or missing a component, is refused by
/// [`BehaviorRules::zone_layout`] with a message naming the field and the gap — instead
/// of silently feeding a permuted tensor to the law.
/// ```
/// # use pyrucast::models::ZoneLayout;
/// // A table says where to read, not what to read: the physics declares its
/// // canonical order, the zone translates it into positions.
/// let lay = ZoneLayout {
///     deformation: vec![2, 0, 1],
///     state: Vec::new(),
///     material: vec![0, 1],
///     optional_material: Vec::new(),
/// };
/// let row = [10.0, 20.0, 30.0];
/// // The convention's first component sits in third position.
/// assert_eq!(row[lay.deformation[0]], 30.0);
/// ```
pub struct ZoneLayout {
    /// Position of each [`BehaviorSubModel::deformation_reads`] component.
    pub deformation: Vec<usize>,
    /// Position of each [`BehaviorSubModel::state_reads`] component in the `start` row.
    pub state: Vec<usize>,
    /// Position of each **required** material component, in
    /// [`SubModelKind::material_components`] order.
    pub material: Vec<usize>,
    /// Position of each **optional** material component, in
    /// [`SubModelKind::optional_material_components`] order;
    /// [`ABSENT_COMPONENT`](crate::containers::field::ABSENT_COMPONENT) where
    /// the caller supplied none.
    pub optional_material: Vec<usize>,
}

/// What a **matrix** kernel reads, resolved once per zone — the counterpart of
/// [`ZoneLayout`] on the element side.
///
/// The two paths of a physics hold the same shape: the point kernel gets a
/// [`ZoneLayout`] from [`BehaviorRules::zone_layout`], the element kernel gets an
/// `ElementLayout` from the `SubModel` rule of its matrix, and neither looks a
/// component up by name. A name search is a string comparison; done inside a
/// per-cell loop it re-proves at every cell what is a property of the *zone*.
///
/// ```
/// # use pyrucast::models::ElementLayout;
/// // A table says where to read. The physics declares its canonical order
/// // (`material_components`, `geometric_reads`), the zone translates it.
/// let lay = ElementLayout {
///     material: vec![1, 0],
///     optional_material: Vec::new(),
///     state: Vec::new(),
/// };
/// let row = [0.3, 210_000.0];
/// // `E` is declared first, but stored second in that particular field.
/// assert_eq!(row[lay.material[0]], 210_000.0);
/// ```
pub struct ElementLayout {
    /// Position of each **required** material component, in
    /// [`SubModelKind::material_components`] order — for a mass, in
    /// [`SubModelKind::mass_components`] order.
    pub material: Vec<usize>,
    /// Position of each **optional** material component, in
    /// [`SubModelKind::optional_material_components`] order;
    /// [`ABSENT_COMPONENT`](crate::containers::field::ABSENT_COMPONENT) where
    /// the caller supplied none. Empty for a mass, which requires all it reads.
    pub optional_material: Vec<usize>,
    /// Position of each [`SubModelKind::geometric_reads`] component in the stress
    /// row — empty for a stiffness and a mass, which read no state.
    pub state: Vec<usize>,
}

/// The error of a cell kernel a physics does not write. The assembler asks a
/// physics only for the kinds of its [`SubModelKind::matrices`]: this names a
/// physics that declares a matrix without its kernel.
pub(crate) fn no_kernel(label: &str, kind: MatrixKind) -> PyrucastError {
    PyrucastError::Message(format!("{label}: no {kind:?} kernel"))
}

/// The layout of `sub`'s `kind` block, or `None` if `kind` is not among its
/// [`matrices`](SubModelKind::matrices) — the seam
/// [`contributions`](SubModelKind::contributions) and the global assembler
/// drive. Built here from the Galerkin layout and the physics'
/// [`layout`](SubModelKind::layout): a physics answers those two, and no
/// physics can redefine this.
pub(crate) fn matrix_layout(
    sub: &(impl SubModelKind + ?Sized),
    kind: MatrixKind,
) -> Option<MatrixLayout> {
    if !sub.matrices().contains(&kind) {
        return None;
    }
    // A term with no cells has no block to compute.
    let fespace = sub.fespace()?;
    let galerkin = MatrixLayout {
        fespaces: vec![fespace.clone()],
        dual_vars: sub.dual_vars(),
        primal_vars: sub.primal_vars(),
        ordering: DofOrdering::NodesThenVars,
        symmetry: Symmetry::Full,
    };
    Some(sub.layout(kind, galerkin))
}

/// How a law's input is produced from the nodal solution — the `B` of
/// `ε = B·u`, **named** by the law ([`BehaviorSubModel::strain_operator`]) and **run**
/// by [`crate::ops::element_field::strain`](fn@crate::ops::element_field::strain).
///
/// The law declares, the operator runs: it holds the solution once for every
/// sub-model, and no law handles a nodal field. Each variant is one of the
/// geometric producers of [`crate::ops::element_field`], applied to the law's own
/// primal unknowns on its [`fespace`](SubModelKind::fespace):
///
/// | variant | producer | what the law reads |
/// |---|---|---|
/// | `Deformation(m)` | `deformation` | a strain measure of the displacement (`eps_xx`, …) |
/// | `Gradient` | `gradient` | the gradient of each unknown (`grad_T_x`, …) |
/// | `Value` | `interp_to_gauss` | the unknown itself at the point (`T`) |
/// | `Beam` | `beam_deformation` | section strains (`eps`, `kappa`, `gamma`, …) |
/// | `Shell(f)` | `shell_deformation` | membrane, curvatures, drilling, shear |
///
/// ```
/// # use pyrucast::models::symmetry::MaterialSymmetry;
/// # use pyrucast::aggregate::Aggregate;
/// # use pyrucast::atoms::{ElementType, Node};
/// # use pyrucast::containers::finite_element_space::FiniteElementSpace;
/// # use pyrucast::containers::mesh::{Mesh, SubMesh};
/// # use pyrucast::containers::model::SubModel;
/// # use pyrucast::coords::Coords;
/// # use pyrucast::handle::Handle;
/// # use pyrucast::models::tensor::Kinematics;
/// # use pyrucast::models::{StrainOperator, SubModelKind};
/// # use pyrucast::ops::element_field::StrainMeasure;
/// # let coords = Handle::new(Coords::new(2).unwrap());
/// # let n: Vec<Node> = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]
/// #     .iter().map(|p| Node::create_in(coords.clone(), p).unwrap()).collect();
/// # let mut sm = SubMesh::new(coords.clone(), ElementType::TRI3);
/// # sm.add_cell(&[n[0].id(), n[1].id(), n[2].id()]).unwrap();
/// # let fes = FiniteElementSpace::lagrange1(&Mesh::from_submesh(sm)).unwrap();
/// # let zone = fes.get(0).unwrap();
/// let solid = SubModel::elasticity(zone.clone(), Kinematics::PlaneStrain, MaterialSymmetry::Isotropic, StrainMeasure::Linear)?;
/// let thermal = SubModel::heat_conduction(zone, MaterialSymmetry::Isotropic)?;
/// let input = |m: &SubModel| m.as_kind().as_behavior().unwrap().strain_operator();
/// // A solid reads the small-strain tensor of its displacement, conduction the
/// // gradient of its temperature: the same `B·u`, two operators.
/// assert_eq!(input(&solid), StrainOperator::Deformation(StrainMeasure::Linear));
/// assert_eq!(input(&thermal), StrainOperator::Gradient);
/// # Ok::<(), pyrucast::PyrucastError>(())
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StrainOperator {
    /// A strain measure of the displacement, one component per axis.
    Deformation(crate::ops::element_field::StrainMeasure),
    /// The gradient of each primal unknown.
    Gradient,
    /// The primal unknowns themselves, interpolated at the points.
    Value,
    /// A beam's section strains; they read `Φ` from the material.
    Beam,
    /// A shell's generalized strains, in the given formulation.
    Shell(shell::ShellFormulation),
}

/// The **law** capability: a pointwise constitutive evaluation producing a
/// state, on top of a sub-model's integration on its
/// [`fespace`](SubModelKind::fespace).
///
/// A [`fespace`](SubModelKind::fespace) says *I integrate on an FE subspace,
/// with material*; a behaviour says *and I have a law evaluated at each point*.
/// The two are not orthogonal — a law is evaluated on a subspace and reads
/// material — hence the supertrait: every behaviour integrates, not every
/// integration has a law.
///
/// The distinction is not academic. A boundary transfer integrates `∫ h NᵀN`
/// and needs the first; its `h·a` is not a law but the coefficient of that same
/// operator applied at a point, and the residual `A·u` follows from the
/// operator itself.
///
/// A physics with a law implements both traits and returns `Some(self)` from
/// [`SubModelKind::as_behavior`]; one without implements `SubModelKind` alone.
///
/// ## The convention every law follows
///
/// A law steps from A to B — the state at A, the strain at B — and computes the
/// stress at B as **the material at B applied to the elastic strain at B**:
/// `σ(B) = C(B) : ε_e(B)`. Elasticity and damage do it directly (their elastic
/// strain is the strain), plasticity through `ε_e = ε − ε_p`. A stress written
/// that way stays secant when the material depends on the state — a modulus
/// that drops with temperature lowers the stress at the same elastic strain —
/// so a step-by-step solver needs no correction when the materials move. An
/// incremental `σ(A) + C(B):Δε` would carry the stress of the old modulus
/// along instead. MFront writes its behaviours the same way.
///
/// ```
/// # use pyrucast::models::symmetry::MaterialSymmetry;
/// # use pyrucast::aggregate::Aggregate;
/// # use pyrucast::atoms::{ElementType, Node};
/// # use pyrucast::containers::finite_element_space::FiniteElementSpace;
/// # use pyrucast::containers::mesh::{Mesh, SubMesh};
/// # use pyrucast::containers::model::SubModel;
/// # use pyrucast::coords::Coords;
/// # use pyrucast::handle::Handle;
/// # use pyrucast::models::{RelationSense, SubModelKind};
/// # use pyrucast::ops::mesh;
/// # let coords = Handle::new(Coords::new(2).unwrap());
/// # let n: Vec<Node> = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]
/// #     .iter().map(|p| Node::create_in(coords.clone(), p).unwrap()).collect();
/// # let mut sm = SubMesh::new(coords.clone(), ElementType::TRI3);
/// # sm.add_cell(&[n[0].id(), n[1].id(), n[2].id()]).unwrap();
/// # let fes = FiniteElementSpace::lagrange1(&Mesh::from_submesh(sm)).unwrap();
/// # let zone = fes.get(0).unwrap();
/// # let imposed = mesh::poi1_from_nodes(&n[..1]).unwrap();
/// # let target = pyrucast::ops::model::heat_conduction(&fes, MaterialSymmetry::Isotropic).unwrap();
/// # let support = SubModel::dirichlet(&imposed, &target, "T", RelationSense::Equality).unwrap();
/// # let volume = SubModel::heat_conduction(zone, MaterialSymmetry::Isotropic).unwrap();
/// // Conduction integrates **and** has a law; a support does neither.
/// assert!(volume.as_kind().fespace().is_some());
/// assert!(volume.as_kind().as_behavior().is_some());
/// assert!(support.as_kind().fespace().is_none());
/// assert!(support.as_kind().as_behavior().is_none());
/// ```
pub trait BehaviorSubModel: Sync {
    /// Output component names of the material-state field produced by
    /// [`integrate_point`](Self::integrate_point) — the dual flux/stress
    /// followed by the updated internal state (`VAR1`), in order.
    fn behavior_output_components(&self) -> Vec<String>;

    /// Components this kernel reads from the **deformation** row, in the slot
    /// order its indices assume — the physics' own convention (`eps_xx`,
    /// `eps_yy`, `eps_xy` for a plane continuum; `grad_T_x`, … for conduction).
    ///
    /// Read once per zone by [`zone_layout`](BehaviorRules::zone_layout), never at a
    /// Gauss point. Declaring it is physics — naming what the law consumes —
    /// and it is what lets the kernel index instead of search.
    fn deformation_reads(&self) -> Vec<String>;

    /// How the input [`deformation_reads`](Self::deformation_reads) names is
    /// produced from the nodal solution — this law's `B`, run by
    /// [`crate::ops::element_field::strain`](fn@crate::ops::element_field::strain).
    ///
    /// **Required**, deliberately: a law that forgot it would have no input, and
    /// a default would hand it someone else's.
    fn strain_operator(&self) -> StrainOperator;

    /// Components this kernel reads from the **previous state** row, in slot
    /// order. Default: none — most laws have no history.
    ///
    /// Every declared component must exist in the state: what a law reads back
    /// is what it wrote, so a mismatch is a real inconsistency, caught once per
    /// zone rather than turned into a silent zero at each point.
    fn state_reads(&self) -> Vec<String> {
        Vec::new()
    }

    /// The material state **at rest**, before any step — the `start` of the first
    /// step. **Provided**: zero on every output component, which is the rest
    /// state of nearly every law (σ = 0, ε = 0, ε_p = 0, p = 0).
    ///
    /// It exists so that `start` is **always** a real field. The alternative —
    /// an `Option` threaded down to the Gauss point — made every physics ask
    /// "is there a state yet?" some tens of millions of times per solve, to
    /// answer the same thing every time; and it is a question about the *step*,
    /// not about the point. The field has to be allocated for the step's output
    /// anyway, so materializing it costs one buffer that was already coming.
    ///
    /// Redefine it where the rest state is **not** the zero state: a law whose
    /// internal variable starts from a material constant (Gurson's initial
    /// porosity `f_0`) seeds it here, once, instead of testing for emptiness at
    /// every Gauss point.
    fn initial_state(&self, material: &SubElementField) -> Result<SubElementField> {
        // The material is read on the law's own subspace: the state is laid
        // on the same one.
        material.same_support_with(self.behavior_output_components())
    }

    /// Whether this domain's law needs the **time increment** — a creep or
    /// viscoplastic law, whose answer depends on how long the step lasted.
    /// Default: `false`.
    ///
    /// Read once, by [`crate::ops::element_field::behavior::integrate`], which
    /// refuses the whole integration when such a law is handed no `dt`. The
    /// kernel then receives a plain `f64` and never asks: the question belongs
    /// to the step, and answering it per Gauss point answered it some tens of
    /// millions of times to say the same thing.
    fn requires_dt(&self) -> bool {
        false
    }

    /// The **continuum** this law stands on, when it has one: its FE subspace,
    /// its kinematics, the strain it reads and the stress it writes. Read by
    /// the operators of a continuum stress or strain, such as
    /// [`von_mises`](fn@crate::ops::element_field::von_mises). Default: none —
    /// a conduction, a bar or a beam has no continuum stress.
    fn continuum(&self) -> Option<&continuum::Continuum> {
        None
    }

    /// The **elastic operator** of this law, when it has one: the continuum it
    /// stands on, whose symmetry of the elastic constants heads its material
    /// contract (`E`, `nu` for an isotropic law).
    ///
    /// It is what a plasticity law predicts with and a damage law degrades —
    /// the `D` of `σ = D:ε`, not the law's own response. Read by
    /// [`elastic_stress`](fn@crate::ops::element_field::elastic_stress) and
    /// [`elastic_strain`](fn@crate::ops::element_field::elastic_strain).
    /// Default: none — a conduction, a bar or a beam has no continuum `D`, and
    /// a continuum law whose material holds no elastic constants of pyrucast
    /// gives none either.
    fn elastic_operator(&self) -> Option<&continuum::Continuum> {
        None
    }

    /// Where this physics' consistent tangent comes from — see
    /// [`TangentSource`]. Default: `Analytic`, which is the truth for every
    /// physics whose tangent is a closed form. A physics that differentiates its
    /// own law numerically says so, and a caller can then decide whether it
    /// wants to pay.
    fn tangent_source(&self) -> TangentSource {
        TangentSource::Analytic
    }

    /// The consistent tangent `D_alg` at **one Gauss point** — the mirror of
    /// [`integrate_point`](Self::integrate_point), and its exact inputs.
    ///
    /// It takes the same row slices for the same reason: the algorithmic tangent
    /// is the derivative of the *step* `ε(B) ↦ σ(B)` at frozen state A, not a
    /// tangent to a surface at a point. Both ends of the step are part of its
    /// definition — and a law differentiated by finite differences literally
    /// re-runs its return map from `start`.
    ///
    /// Writes the full-3-D `6×6` modulus into `d`, a **caller-owned** buffer
    /// living outside the Gauss loop: this kernel allocates nothing, exactly
    /// like [`integrate_point`](Self::integrate_point). The reduction to the
    /// kinematics' Voigt size is the caller's business.
    ///
    /// Default: errors — not every physics has a tangent of its own.
    #[allow(clippy::too_many_arguments)]
    fn tangent_point(
        &self,
        _geom: &CellGeom,
        _g: usize,
        _lay: &ZoneLayout,
        _start: &[f64],
        _end: &[f64],
        _material: &[f64],
        _dt: f64,
        _d: &mut [[f64; 6]; 6],
    ) -> Result<()> {
        Err(PyrucastError::Message(
            "no tangent kernel — tangent_point is undefined for this physics".into(),
        ))
    }

    /// Constitutive law at **one Gauss point** — the pure, sequential kernel a
    /// physics author writes. Integrates the step **A → B** for cell `geom.cell`
    /// at Gauss point `g`:
    ///
    /// Every input is the **row of this Gauss point** — a borrowed slice of the
    /// field's own buffer, never a copy — read through `lay`:
    ///
    /// - `end` is the **end-of-step** kinematics ε(B) (the strain, the
    ///   temperature gradient `∇T`, …) produced by a *geometric* operator, in
    ///   [`deformation_reads`](Self::deformation_reads) order;
    /// - `start` is the **converged state at the start of the step A** — the
    ///   dual flux/stress σ(A), the internal variables `VAR(A)`, and (for laws
    ///   that form an increment) the start-of-step kinematics ε(A). It is
    ///   **always** a real row: on the first step it is
    ///   [`initial_state`](Self::initial_state), the rest state;
    /// - `material` is this cell's material data, empty for a physics that
    ///   declares none;
    /// - `dt` is the time increment, `0.0` for a rate-independent law — a law
    ///   that needs one is guaranteed to get it, because
    ///   [`crate::ops::element_field::behavior::integrate`] refuses the whole
    ///   integration otherwise.
    ///
    /// Write the [`behavior_output_components`](Self::behavior_output_components)
    /// values — the material state at B (σ(B), `VAR(B)`, and any echoed ε(B)) —
    /// into `out`. It **never sees rayon or a lock**:
    /// [`integrate_zone`](BehaviorRules::integrate_zone) drives it in parallel
    /// over all cells.
    ///
    /// Two invariants hold here, and they are what makes this kernel fast: **no
    /// test that upstream already settled** (a component's presence, a field's
    /// shape, an absent increment) and **no dynamic allocation** — no `Vec`, no
    /// `String`, no `format!`, no intermediate struct. What is left is the
    /// physics, including its own branches.
    // A constitutive kernel legitimately needs its geometry, the Gauss index,
    // its layout, the A→B kinematics, material, time step and output slot.
    #[allow(clippy::too_many_arguments)]
    fn integrate_point(
        &self,
        geom: &CellGeom,
        g: usize,
        lay: &ZoneLayout,
        start: &[f64],
        end: &[f64],
        material: &[f64],
        dt: f64,
        out: &mut [f64],
    ) -> Result<()>;
}

/// The rules of a law, compiled for each physics: resolving its names against
/// the fields of a zone, and driving [`integrate_point`](BehaviorSubModel::integrate_point)
/// over the zone. Every sub-model with a law has them through the blanket impl
/// below, which is the only one: an `impl BehaviorRules for X` written by a
/// physics would conflict with it and not compile, so no physics redefines a
/// rule. Being compiled for each type, the call to `integrate_point` at every
/// Gauss point is direct, and the compiler may inline it; through a
/// `&dyn BehaviorSubModel` it would be a virtual call per point.
///
/// [`SubModelKind::as_behavior`] hands a `&dyn BehaviorRules`, which also
/// answers the methods of [`BehaviorSubModel`] and [`SubModelKind`].
///
/// ```
/// # use pyrucast::models::symmetry::MaterialSymmetry;
/// # use pyrucast::aggregate::Aggregate;
/// # use pyrucast::atoms::{ElementType, Node};
/// # use pyrucast::containers::element_field::SubElementField;
/// # use pyrucast::containers::finite_element_space::FiniteElementSpace;
/// # use pyrucast::containers::mesh::{Mesh, SubMesh};
/// # use pyrucast::containers::model::SubModel;
/// # use pyrucast::coords::Coords;
/// # use pyrucast::handle::Handle;
/// # use pyrucast::models::{BehaviorRules, BehaviorSubModel, SubModelKind};
/// # let coords = Handle::new(Coords::new(2).unwrap());
/// # let n: Vec<Node> = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]
/// #     .iter().map(|p| Node::create_in(coords.clone(), p).unwrap()).collect();
/// # let mut sm = SubMesh::new(coords.clone(), ElementType::TRI3);
/// # sm.add_cell(&[n[0].id(), n[1].id(), n[2].id()]).unwrap();
/// # let fes = FiniteElementSpace::lagrange1(&Mesh::from_submesh(sm)).unwrap();
/// # let zone = fes.get(0).unwrap();
/// let volume = SubModel::heat_conduction(zone.clone(), MaterialSymmetry::Isotropic)?;
/// let law = volume.as_kind().as_behavior().unwrap();
/// // The names the law reads, resolved once for the zone into positions.
/// let gradient = SubElementField::new(zone.clone(), law.deformation_reads())?;
/// let material = SubElementField::new(zone.clone(), law.material_components())?;
/// let rest = law.initial_state(&material)?;
/// let lay = law.zone_layout(&rest, &gradient, &material)?;
/// assert_eq!(lay.deformation.len(), 2); // ∂T/∂x and ∂T/∂y
/// # Ok::<(), pyrucast::PyrucastError>(())
/// ```
pub trait BehaviorRules: BehaviorSubModel + SubModelKind {
    /// Resolve this physics' conventions against the fields it will actually be
    /// handed — **the upstream half of index-based reading**, and the only place
    /// component names are matched at all.
    ///
    /// Required components must be
    /// present (a missing one names itself in the error); optional material
    /// components may be absent, marked
    /// [`ABSENT_COMPONENT`](crate::containers::field::ABSENT_COMPONENT).
    fn zone_layout(
        &self,
        start: &SubElementField,
        end: &SubElementField,
        material: &SubElementField,
    ) -> Result<ZoneLayout> {
        let def_names = self.deformation_reads();
        let state_names = self.state_reads();
        let mat_names = self.material_components();
        let def_refs: Vec<&str> = def_names.iter().map(String::as_str).collect();
        let state_refs: Vec<&str> = state_names.iter().map(String::as_str).collect();
        let mat_refs: Vec<&str> = mat_names.iter().map(String::as_str).collect();
        Ok(ZoneLayout {
            deformation: end.resolve_components(&def_refs, "end of step")?,
            state: start.resolve_components(&state_refs, "start of step")?,
            material: material.resolve_components(&mat_refs, "material")?,
            optional_material: material
                .resolve_optional_components(self.optional_material_components()),
        })
    }

    /// Integrate the constitutive law over one zone: drive the
    /// point kernel [`integrate_point`](BehaviorSubModel::integrate_point) in parallel over
    /// the behaviour FE subspace via [`kernel::element_pointwise`].
    ///
    /// This is the **incremental montage** A → B: `end` carries the
    /// end-of-step kinematics ε(B) alone, and `start` — the *converged output of
    /// the previous step*, or [`initial_state`](BehaviorSubModel::initial_state) on the
    /// first one — carries the whole state at A (σ(A), `VAR(A)`, ε(A)).
    /// Returns the **material-state** field
    /// at B: the dual flux/stress followed by the updated internal-state
    /// variables (`VAR1`), which becomes the next step's `start`. Where the
    /// stiffness is the *linearization* of the law, this is its *exact*
    /// response: for a linear law the two agree
    /// (`∫ Bᵀ·flux = K·u`); a non-linear law departs from that tangent.
    ///
    /// The **layout is resolved here**, once, and `dt` captured by the point
    /// closure: below this line the kernel indexes and computes, and does
    /// nothing else.
    fn integrate_zone(
        &self,
        start: &Handle<SubElementField>,
        end: &Handle<SubElementField>,
        material: &Handle<SubElementField>,
        dt: f64,
    ) -> Result<SubElementField> {
        let fespace = self
            .fespace()
            .expect("a sub-model with a law integrates on its FE subspace");
        let out_components = self.behavior_output_components();
        let fields = ReadGuards::read([start, end, material]);
        let (start, end, material) = (&fields[0], &fields[1], &fields[2]);
        // One resolution per zone, against the fields actually handed over —
        // which is also where a hand-built field is refused.
        let lay = self.zone_layout(start, end, material)?;
        kernel::element_pointwise(
            fespace,
            end,
            start,
            material,
            out_components,
            |geom, g, end, start, mat, out| {
                self.integrate_point(geom, g, &lay, start, end, mat, dt, out)
            },
        )
    }
}

impl<T: BehaviorSubModel + SubModelKind> BehaviorRules for T {}

/// Declare a physics' **parent-level operator** and its Python twin, from a
/// single place in the physics' own file.
///
/// The author of a physics writes physics and documentation; the plumbing —
/// the sweep, the `#[pyfunction]`, the stub attribute, the unwrapping of the
/// Python wrappers — is emitted here. They never open `src/py/`.
///
/// Two doc blocks, because the two audiences differ: the Rust one carries the
/// `///` comment and its doctest, the Python one a string literal, which is
/// what lands in the `.pyi`. Sharing a single block would put a Rust doctest
/// into a Python docstring. Same shape as `define_polymorphic_pyfunction!` in
/// `src/py/ops/field.rs`, the house precedent.
///
/// What it emits for `truss` — declared `truss(fespace, strain_measure:
/// StrainMeasure = StrainMeasure::Linear) via SubModel::truss` — is an ordinary
/// function: it sweeps the FE space, one sub-model per subspace, and Rust passes
/// the argument the Python face defaults. That default is written into the Rust
/// documentation, so that a Rust reader knows what the Python one gets by
/// saying nothing.
///
/// ```
/// # use pyrucast::aggregate::Aggregate;
/// # use pyrucast::atoms::{ElementType, Node};
/// # use pyrucast::containers::finite_element_space::FiniteElementSpace;
/// # use pyrucast::containers::mesh::{Mesh, SubMesh};
/// # use pyrucast::coords::Coords;
/// # use pyrucast::handle::Handle;
/// # use pyrucast::ops::element_field::StrainMeasure;
/// # use pyrucast::ops::model;
/// # let coords = Handle::new(Coords::new(2).unwrap());
/// # let n: Vec<Node> = [[0.0, 0.0], [1.0, 0.0], [2.0, 0.0]]
/// #     .iter().map(|p| Node::create_in(coords.clone(), p).unwrap()).collect();
/// # let mut left = SubMesh::new(coords.clone(), ElementType::SEG2);
/// # left.add_cell(&[n[0].id(), n[1].id()])?;
/// # let mut right = SubMesh::new(coords.clone(), ElementType::SEG2);
/// # right.add_cell(&[n[1].id(), n[2].id()])?;
/// # let bars = Mesh::from_submesh(left).union(&Mesh::from_submesh(right))?;
/// let fes = FiniteElementSpace::lagrange1(&bars)?;
/// assert_eq!(fes.len(), 2);
/// let cables = model::truss(&fes, StrainMeasure::GreenLagrange)?;
/// assert_eq!(cables.len(), fes.len());
/// # Ok::<(), pyrucast::PyrucastError>(())
/// ```
#[macro_export]
macro_rules! physics_operator {

    // ── Alias: a named facade over a generic operator ───────────────────────
    //
    // Flow and damage laws are **attributes** of one single physics (cf.
    // `models::plasticity::law`), not extra physics. They nonetheless read better
    // named at the call site — `drucker_prager(fespace, k, strain_measure)` rather
    // than `plasticity(fespace, k, PlasticLaw::DruckerPrager, strain_measure)`. The facade
    // duplicates nothing: it forwards to the generic operator.
    //
    // Every such facade is a continuum law, and every continuum law reads a
    // strain measure, so the arm adds it after the declared arguments: Rust
    // passes it explicitly, the Python face takes it as `strain_measure`,
    // `"linear"` unless said otherwise — one name, each language its idiom.
    //
    // Every facade also takes the same `kinematics`, so the Python docstring
    // ends with sections the arm writes once for all — the parameters
    // `fespace`, `kinematics` and `strain_measure`, the return, the errors —:
    // `python:` gives only the first line and the law's own description.
    (
        $(#[$rust_doc:meta])*
        pub fn $name:ident(fespace $(, $arg:ident : $ty:ty)* $(,)?) = $target:path, $fixed:expr;
        python: $py_doc:literal
    ) => {
        $(#[$rust_doc])*
        ///
        /// The Python face defaults `strain_measure` to `StrainMeasure::Linear`.
        pub fn $name(
            fespace: &$crate::containers::finite_element_space::FiniteElementSpace,
            $($arg: $ty,)*
            strain_measure: $crate::ops::element_field::StrainMeasure,
        ) -> $crate::error::Result<$crate::containers::model::Model> {
            $target(fespace, $($arg,)* $fixed, strain_measure)
        }

        #[cfg(feature = "python-api")]
        $crate::paste::paste! {
        /// The Python face of this physics — generated, never hand-written.
        pub mod [<$name _py>] {
            #[allow(unused_imports)]
            use super::*;

            #[doc = $py_doc]
            #[doc = "\n\n# Parameters\n\n- `fespace`: the FE space; one sub-model per subspace.\n- `kinematics`: `\"plane_stress\"`, `\"plane_strain\"` or `\"axisymmetric\"` on a\n  2-D space, `\"full_3d\"` (also `\"solid\"`) on a 3-D one. `\"axisymmetric\"`\n  requires a geometry built with `Coords.axisymmetric()`.\n- `strain_measure`: the strain the law reads: `\"linear\"` (small strains, the\n  default), `\"green_lagrange\"` (large rotations) or `\"hencky\"` (large plastic\n  strains); the stress it writes is the dual, named after it (`sigma_*`,\n  `S_*`, `T_*`).\n\n# Returns\n\nA `Model` with one sub-model per subspace of `fespace`; the material is\nsupplied at assembly and integration time.\n\n# Raises\n\n- `ValueError` for an unknown `kinematics` or `strain_measure`.\n- `RuntimeError` if `kinematics` does not match the dimension of the space,\n  if `\"axisymmetric\"` meets a geometry that is not, for a measure that is not\n  a strain a law reads (`\"gradient\"`, `\"jacobian\"`, …), or on a\n  `MODEL_EMBEDDED` subspace."]
            #[cfg_attr(feature = "stub-gen", ::pyo3_stub_gen::derive::gen_stub_pyfunction)]
            #[::pyo3::pyfunction]
            #[pyo3(signature = (
                fespace, $($arg,)*
                strain_measure = $crate::ops::element_field::StrainMeasure::Linear
            ))]
            pub fn $name(
                fespace: ::pyo3::PyRef<$crate::py::finite_element_space::PyFiniteElementSpace>,
                $($arg: $ty,)*
                strain_measure: $crate::ops::element_field::StrainMeasure,
            ) -> ::pyo3::PyResult<$crate::py::model::PyModel> {
                Ok($crate::py::model::PyModel {
                    inner: $target(&fespace.inner, $($arg,)* $fixed, strain_measure)?,
                })
            }
        } }
    };
    // ── Physics bearing on a target model ───────────────────────────────────
    //
    // A load introduces no unknown: it writes into the dual row of **another**
    // physics. It therefore needs the model it loads — to check there that the
    // row exists and to inherit its nature, which the row name alone is not
    // enough to settle. The fespace stays first: it is what one sweeps, and
    // the target is only one more argument.
    (
        $(#[$rust_doc:meta])*
        pub fn $name:ident(fespace, target $(, $arg:ident : $ty:ty)* $(,)?) via $sub:path;
        python: $py_doc:literal
    ) => {
        $(#[$rust_doc])*
        pub fn $name(
            fespace: &$crate::containers::finite_element_space::FiniteElementSpace,
            target: &$crate::containers::model::Model,
            $($arg: $ty,)*
        ) -> $crate::error::Result<$crate::containers::model::Model> {
            #[allow(clippy::clone_on_copy)]
            $crate::ops::model::spanning(fespace, |zone| $sub(zone, target $(, $arg.clone())*))
        }

        #[cfg(feature = "python-api")]
        $crate::paste::paste! {
        /// The Python face of this physics — generated, never hand-written.
        pub mod [<$name _py>] {
            #[allow(unused_imports)]
            use super::*;

            #[doc = $py_doc]
            #[cfg_attr(feature = "stub-gen", ::pyo3_stub_gen::derive::gen_stub_pyfunction)]
            #[::pyo3::pyfunction]
            pub fn $name(
                fespace: ::pyo3::PyRef<$crate::py::finite_element_space::PyFiniteElementSpace>,
                target: ::pyo3::PyRef<$crate::py::model::PyModel>,
                $($arg: $ty,)*
            ) -> ::pyo3::PyResult<$crate::py::model::PyModel> {
                Ok($crate::py::model::PyModel {
                    inner: super::$name(&fespace.inner, &target.inner $(, $arg)*)?,
                })
            }
        } }
    };
    // ── Physics bearing on two models ───────────────────────────────────────
    //
    // A coupling between two physics of different natures reads each side on
    // the model that owns it — the displacements on the structure, the
    // potential on the fluid — where a load reads its row on one target. The
    // fespace stays first, the two models follow in the order the physics
    // names them. This arm comes before the next: the next would take a
    // `Model` for a plain argument.
    (
        $(#[$rust_doc:meta])*
        pub fn $name:ident(fespace, $first:ident: Model, $second:ident: Model $(,)?) via $sub:path;
        python: $py_doc:literal
    ) => {
        $(#[$rust_doc])*
        pub fn $name(
            fespace: &$crate::containers::finite_element_space::FiniteElementSpace,
            $first: &$crate::containers::model::Model,
            $second: &$crate::containers::model::Model,
        ) -> $crate::error::Result<$crate::containers::model::Model> {
            $crate::ops::model::spanning(fespace, |zone| $sub(zone, $first, $second))
        }

        #[cfg(feature = "python-api")]
        $crate::paste::paste! {
        /// The Python face of this physics — generated, never hand-written.
        pub mod [<$name _py>] {
            #[allow(unused_imports)]
            use super::*;

            #[doc = $py_doc]
            #[cfg_attr(feature = "stub-gen", ::pyo3_stub_gen::derive::gen_stub_pyfunction)]
            #[::pyo3::pyfunction]
            pub fn $name(
                fespace: ::pyo3::PyRef<$crate::py::finite_element_space::PyFiniteElementSpace>,
                $first: ::pyo3::PyRef<$crate::py::model::PyModel>,
                $second: ::pyo3::PyRef<$crate::py::model::PyModel>,
            ) -> ::pyo3::PyResult<$crate::py::model::PyModel> {
                Ok($crate::py::model::PyModel {
                    inner: super::$name(&fespace.inner, &$first.inner, &$second.inner)?,
                })
            }
        } }
    };
    // ── Physics on its FE space alone ───────────────────────────────────────
    //
    // An argument may carry a **Python** default (`arg: T = default`): Rust has
    // no default arguments, so its caller passes it explicitly, while the
    // Python face takes it as a keyword — one name, each language its idiom.
    (
        $(#[$rust_doc:meta])*
        pub fn $name:ident(fespace $(, $arg:ident : $ty:ty $(= $default:expr)?)* $(,)?) via $sub:path;
        python: $py_doc:literal
    ) => {
        $(#[$rust_doc])*
        $($(
            #[doc = ""]
            #[doc = concat!(
                "The Python face defaults `", stringify!($arg), "` to `", stringify!($default), "`."
            )]
        )?)*
        pub fn $name(
            fespace: &$crate::containers::finite_element_space::FiniteElementSpace,
            $($arg: $ty,)*
        ) -> $crate::error::Result<$crate::containers::model::Model> {
            // A non-`Copy` argument (`Vec<(String, String)>`) would be moved at
            // the first zone: the closure is `FnMut`, it sees several. So we
            // clone, which costs nothing on the enums.
            #[allow(clippy::clone_on_copy)]
            $crate::ops::model::spanning(fespace, |zone| $sub(zone $(, $arg.clone())*))
        }

        #[cfg(feature = "python-api")]
        $crate::paste::paste! {
        /// The Python face of this physics — generated, never hand-written.
        pub mod [<$name _py>] {
            // The argument types are written in the scope of the physics' own
            // file; a physics without arguments imports none.
            #[allow(unused_imports)]
            use super::*;

            #[doc = $py_doc]
            #[cfg_attr(feature = "stub-gen", ::pyo3_stub_gen::derive::gen_stub_pyfunction)]
            #[::pyo3::pyfunction]
            #[pyo3(signature = (fespace $(, $arg $(= $default)?)*))]
            pub fn $name(
                fespace: ::pyo3::PyRef<$crate::py::finite_element_space::PyFiniteElementSpace>,
                $($arg: $ty,)*
            ) -> ::pyo3::PyResult<$crate::py::model::PyModel> {
                Ok($crate::py::model::PyModel {
                    inner: super::$name(&fespace.inner $(, $arg)*)?,
                })
            }
        } }
    };
}
