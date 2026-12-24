//! Physical model — orchestrator of sub-models that assemble into a
//! [`crate::containers::matrix::Matrix`].
//!
//! The model layer is the **physics-aware** counterpart of the
//! geometry layer (`Mesh`, `SubMesh`) and the interpolation layer
//! (`FiniteElementSpace`, `SubFiniteElementSpace`). A [`Model`] is an aggregate of
//! [`SubModel`]s; each [`SubModel`] is one physics instance (a variant of
//! the enum) that owns its supports and dispatches its behaviour through
//! the [`SubModelKind`] trait. The Model is a pure orchestrator: it enumerates
//! the DOFs of its sub-models, dimensions a
//! [`crate::containers::matrix::Matrix`], and
//! loops over the sub-models to accumulate the contributions.
//!
//! # Architecture
//!
//! ```text
//! Model
//! ├── subs: Vec<Handle<SubModel>>
//! ├── matrix_patterns                 # sparsity per MatrixKind, built once
//! ├── primal_vars(): Vec<String>      # union over sub-models — columns
//! └── dual_vars():   Vec<String>      # union over sub-models — rows
//!
//! ops::model (operators, not Model methods) — declares the physics
//! ├── heat_conduction(fes, symmetry) -> Model   # one sub-model per subspace
//! └── dirichlet(...)                 -> Model   # composed with `union` / `|`
//!
//! ops::matrix (operators, not Model methods)
//! ├── stiffness(model, materials) -> Matrix   # rows: dual × cols: primal
//! └── mass(model, materials)      -> Matrix   # same DOF layout, may be empty
//!
//! SubModel  (enum: storage + serialization; dispatch via as_kind())
//! ├── ScalarDiffusion(ScalarDiffusion)
//! ├── Relations(Relations)             # constraints = Lagrange multipliers
//! └── ...
//!
//! SubModelKind  (trait: what changes from one physics to the next)
//! └── label / fespace / primal_vars / dual_vars / matrices / element_stiffness / ...
//! ```
//!
//! The right-hand side comes from three sources, added together before the
//! solve:
//!
//! - [`external_forces`](crate::ops::node_field::external_forces()) — the
//!   loads the model declares: a [`flux`](crate::ops::model::flux()), the
//!   ambient part of a boundary exchange, the gap of a contact;
//! - [`SubModel::constraint_rhs`] — the values a constraint imposes;
//! - any [`crate::containers::node_field::NodeField`] the user builds on
//!   `model.dual_vars()`.
//!
//! # Lagrange multipliers and DOF identification
//!
//! Every constraint sub-model (Dirichlet, MPC, embedded, mean value, contact)
//! introduces new DOFs of two kinds, both living on its **multiplier nodes** —
//! one per relation, minted by the constraint in the same `Coords`, beside a
//! node of the relation (at the mean position of its nodes for a mean value),
//! and reached through `multiplier_mesh`:
//!
//! - the **primal** of the constraint sub-model is `lambda`
//!   ([`MULTIPLIER`](crate::models::MULTIPLIER)) at the multiplier nodes — the
//!   Lagrange multiplier itself, an unknown of the augmented system whose
//!   solved value is the opposite of the reaction;
//! - the **dual** of the constraint sub-model is `imposed`
//!   ([`IMPOSED`](crate::models::IMPOSED)) at the multiplier nodes — the
//!   constraint equation row, and the slot at which the user writes the
//!   imposed value.
//!
//! Both names are shared by every constraint: a relation is a relation once in
//! the matrix, and two relations never meet on a DOF since each owns its
//! multiplier node.
//!
//! Distinct `(NodeId, field_name)` pairs keep these multiplier DOFs apart from
//! the primary DOFs. The blocks `C` (constraint) and `Cᵀ` (its transpose — the
//! reaction in the target's `target_dual` row) are stored explicitly and each
//! marked **non-symmetric**: only their union `C ∪ Cᵀ` is symmetric, a global
//! property of the saddle-point system.
//!
//! # Example: 1-D heat conduction with a Dirichlet condition
//!
//! ```
//! # use pyrucast::models::symmetry::MaterialSymmetry;
//! use pyrucast::aggregate::Aggregate;
//! use pyrucast::atoms::NodeId;
//! use pyrucast::coords::Coords;
//! use pyrucast::containers::element_field::SubElementField;
//! use pyrucast::atoms::ElementType;
//! use pyrucast::containers::finite_element_space::FiniteElementSpace;
//! use pyrucast::containers::mesh::{Mesh, SubMesh};
//! use pyrucast::containers::field::SubField;
//! use pyrucast::containers::model::{Model, SubModel};
//! use pyrucast::atoms::Node;
//! use pyrucast::ops::matrix;
//! use pyrucast::handle::Handle;
//!
//! // 1-D Coords with two nodes spanning [0, 1].
//! let coords = Handle::new(Coords::new(1).unwrap());
//! let a = Node::create_in(coords.clone(), &[0.0]).unwrap();
//! let b = Node::create_in(coords.clone(), &[1.0]).unwrap();
//! let mut mesh = Mesh::from_submesh(SubMesh::new(coords.clone(), ElementType::SEG2));
//! mesh.add_cell(&[a.id(), b.id()]).unwrap();
//! let fes = FiniteElementSpace::lagrange1(&mesh).unwrap();
//! let sub = fes.get(0).unwrap();
//!
//! // Conductivity k = 1, uniform — passed at assembly time, not stored in the model.
//! let mut mat = SubElementField::new(sub.clone(), vec!["k".into()]).unwrap();
//! mat.set_uniform("k", 1.0).unwrap();
//! use pyrucast::containers::element_field::ElementField;
//! let mut materials = ElementField::empty();
//! materials.add_sub(Handle::new(mat)).unwrap();
//!
//! let mut model = Model::empty();
//! model
//!     .add_sub(Handle::new(SubModel::heat_conduction(sub, MaterialSymmetry::Isotropic).unwrap()))
//!     .unwrap();
//! // Dirichlet on node `a`: the imposed POI1 mesh; the constraint mints its
//! // multiplier node beside it.
//! let imposed = Mesh::from_submesh(SubMesh::poi1_from_nodes(std::slice::from_ref(&a)).unwrap());
//! model
//!     .add_sub(Handle::new(
//!         SubModel::dirichlet(&imposed, &model, "T", Default::default())
//!             .unwrap(),
//!     ))
//!     .unwrap();
//!
//! let k = pyrucast::ops::matrix::stiffness(&model, &materials).unwrap();
//! // 2 real DOFs ("T") + 1 multiplier DOF + 2 real rows ("q") + 1 multiplier row.
//! assert_eq!(k.n_rows().unwrap(), 3);
//! assert_eq!(k.n_cols().unwrap(), 3);
//! ```

use crate::aggregate::Aggregate;
use crate::atoms::NodeId;
use crate::containers::element_field::SubElementField;
use crate::containers::field::SubField;
use crate::containers::finite_element_space::{FiniteElementSpace, SubFiniteElementSpace};
use crate::containers::matrix::AssemblyPattern;
use crate::containers::mesh::Mesh;
use crate::containers::node_field::{NodeField, SubNodeField};
use crate::coords::Coords;
use crate::error::{PyrucastError, Result};
use crate::handle::Handle;
use crate::models::beam::Beam;
use crate::models::continuum::{Continuum, Law};
use crate::models::elasticity::law::ElasticLaw;
use crate::models::mfront::MFrontLaw;
use crate::models::relations::Relations;
use crate::models::scalar_diffusion::{Quantity, ScalarDiffusion};
use crate::models::symmetry::MaterialSymmetry;
use crate::models::tensor::Kinematics;
use crate::models::{
    acoustic_fluid, boundary_transfer, contact, damage, fluid_structure, flux, interface_transfer,
    plasticity, radiation, shell, truss, ElementLayout, MatrixKind, MatrixLayout, Physics,
    RelationSense, SubModelKind,
};
use crate::ops::element_field::StrainMeasure;
use serde::{Deserialize, Serialize};
use std::fmt;
use std::sync::{Arc, OnceLock};

// ─── SubModel ──────────────────────────────────────────────────────────────

/// One physics instance, bound to its supports (FE spaces, materials, node
/// sets). A [`Model`] is a `Vec<Handle<SubModel>>`.
///
/// This enum is a **pure storage + dispatch** shell: it derives
/// `Serialize`/`Deserialize` (so models persist through the `bincode`
/// backbone), and forwards every behavioural call to the variant's
/// [`SubModelKind`] implementation through [`SubModel::as_kind`]. All physics
/// logic lives in the per-variant structs under [`crate::models`].
///
/// Adding a physics means adding **one variant here** and **one arm to
/// [`SubModel::as_kind`]** — no other site in this file changes.
///
/// ```
/// # use pyrucast::aggregate::Aggregate;
/// # use pyrucast::atoms::{ElementType, Node};
/// # use pyrucast::containers::finite_element_space::FiniteElementSpace;
/// # use pyrucast::containers::mesh::{Mesh, SubMesh};
/// # use pyrucast::containers::model::{Model, SubModel};
/// # use pyrucast::coords::Coords;
/// # use pyrucast::handle::Handle;
/// # use pyrucast::models::tensor::Kinematics;
/// # use pyrucast::models::symmetry::MaterialSymmetry;
/// # use pyrucast::models::{Physics, RelationSense};
/// # use pyrucast::ops::mesh;
/// # let coords = Handle::new(Coords::new(2).unwrap());
/// # let n: Vec<Node> = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]
/// #     .iter().map(|p| Node::create_in(coords.clone(), p).unwrap()).collect();
/// # let mut sm = SubMesh::new(coords.clone(), ElementType::TRI3);
/// # sm.add_cell(&[n[0].id(), n[1].id(), n[2].id()]).unwrap();
/// # let body = Mesh::from_submesh(sm);
/// # let fes = FiniteElementSpace::lagrange1(&body).unwrap();
/// # let target = pyrucast::ops::model::heat_conduction(&fes, MaterialSymmetry::Isotropic).unwrap();
/// # let zone = fes.get(0).unwrap();
/// # let imposed = mesh::poi1_from_nodes(&n[..1]).unwrap();
/// // One variant per physics; all the rest of the code goes through
/// // `as_kind()` rather than redoing the `match`.
/// let m = SubModel::heat_conduction(zone.clone(), MaterialSymmetry::Isotropic)?;
/// assert!(matches!(m, SubModel::ScalarDiffusion(_)));
/// assert_eq!(m.physics(), &[Physics::Thermal]);
/// # Ok::<(), pyrucast::PyrucastError>(())
/// ```
#[derive(Serialize, Deserialize)]
pub enum SubModel {
    /// The diffusion of one scalar: heat conduction, or the Fickian diffusion of
    /// one species — see [`ScalarDiffusion`].
    ScalarDiffusion(ScalarDiffusion),
    /// Surface exchange with an imposed ambient (Robin / film) — see
    /// [`boundary_transfer::BoundaryTransfer`].
    BoundaryTransfer(boundary_transfer::BoundaryTransfer),
    /// Linear relations imposed through Lagrange multipliers — see
    /// [`Relations`]; built by [`SubModel::dirichlet`], [`SubModel::mpc`],
    /// [`SubModel::embedded`] and [`SubModel::mean_value`].
    Relations(Relations),
    /// Node-to-surface contact (unilateral, frictionless) — see
    /// [`contact::Contact`].
    Contact(contact::Contact),
    /// Truss / bar (axial-force) element — see [`truss::Truss`].
    Truss(truss::Truss),
    /// A continuum (2-D plane / axisymmetric / 3-D solid) under one law:
    /// elasticity, plasticity, damage or a law compiled by MFront — see
    /// [`Continuum`] and [`Law`].
    Continuum(Continuum),
    /// A beam, in a 1-D, plane or space configuration read from the mesh:
    /// Timoshenko, or Bernoulli without shear — see [`Beam`].
    Beam(Beam),
    // New variants go **at the end**: `bincode` serialises the variant index, so
    // inserting one in the middle would silently misread every saved model.
    /// Exchange law across an interface between two meshes — see
    /// [`interface_transfer::InterfaceTransfer`].
    InterfaceTransfer(interface_transfer::InterfaceTransfer),
    /// Radiation to infinity (Stefan-Boltzmann boundary) — see
    /// [`radiation::Radiation`].
    Radiation(radiation::Radiation),
    /// Shell — see [`shell::Shell`].
    Shell(shell::Shell),
    /// Distributed load — see [`flux::Flux`]. The first variant whose whole term
    /// is on the right of `Σ f_int = Σ f_ext`.
    Flux(flux::Flux),
    /// Acoustic fluid in pressure and potential — see
    /// [`acoustic_fluid::AcousticFluid`].
    AcousticFluid(acoustic_fluid::AcousticFluid),
    /// Fluid–structure coupling on a wet wall — see
    /// [`fluid_structure::FluidStructure`].
    FluidStructure(fluid_structure::FluidStructure),
    /// Distributed load on a beam — see [`flux::BeamFlux`].
    BeamFlux(flux::BeamFlux),
}

impl SubModel {
    /// Borrow the variant as its [`SubModelKind`] behaviour. This is the
    /// **only** per-variant `match` in the model layer; every generic
    /// method (variable names, material contract, assembly, rendering)
    /// dispatches through it.
    ///
    /// ```
    /// # use pyrucast::aggregate::Aggregate;
    /// # use pyrucast::atoms::{ElementType, Node};
    /// # use pyrucast::containers::finite_element_space::FiniteElementSpace;
    /// # use pyrucast::containers::mesh::{Mesh, SubMesh};
    /// # use pyrucast::containers::model::{Model, SubModel};
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # use pyrucast::models::tensor::Kinematics;
    /// # use pyrucast::models::symmetry::MaterialSymmetry;
    /// # use pyrucast::models::{Physics, RelationSense};
    /// # use pyrucast::ops::mesh;
    /// # let coords = Handle::new(Coords::new(2).unwrap());
    /// # let n: Vec<Node> = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]
    /// #     .iter().map(|p| Node::create_in(coords.clone(), p).unwrap()).collect();
    /// # let mut sm = SubMesh::new(coords.clone(), ElementType::TRI3);
    /// # sm.add_cell(&[n[0].id(), n[1].id(), n[2].id()]).unwrap();
    /// # let body = Mesh::from_submesh(sm);
    /// # let fes = FiniteElementSpace::lagrange1(&body).unwrap();
    /// # let target = pyrucast::ops::model::heat_conduction(&fes, MaterialSymmetry::Isotropic).unwrap();
    /// # let zone = fes.get(0).unwrap();
    /// # let imposed = mesh::poi1_from_nodes(&n[..1]).unwrap();
    /// // The model layer's only per-variant `match`: everything else
    /// // — variable names, material contract, assembly — goes through it.
    /// let m = SubModel::heat_conduction(zone.clone(), MaterialSymmetry::Isotropic)?;
    /// assert_eq!(m.as_kind().primal_vars(), vec!["T".to_string()]);
    /// # Ok::<(), pyrucast::PyrucastError>(())
    /// ```
    pub fn as_kind(&self) -> &dyn SubModelKind {
        match self {
            SubModel::ScalarDiffusion(p) => p,
            SubModel::BoundaryTransfer(p) => p,
            SubModel::Relations(p) => p,
            SubModel::Contact(p) => p,
            SubModel::Truss(p) => p,
            SubModel::Continuum(p) => p,
            SubModel::Beam(p) => p,
            SubModel::InterfaceTransfer(p) => p,
            SubModel::Radiation(p) => p,
            SubModel::Shell(p) => p,
            SubModel::Flux(p) => p,
            SubModel::AcousticFluid(p) => p,
            SubModel::FluidStructure(p) => p,
            SubModel::BeamFlux(p) => p,
        }
    }

    /// Acoustic-fluid sub-model on a volume FE subspace: unknowns `p` and
    /// `phi`, material `rho` and `c` supplied at assembly time. See
    /// [`acoustic_fluid::AcousticFluid::new`].
    ///
    /// ```
    /// # use pyrucast::aggregate::Aggregate;
    /// # use pyrucast::atoms::{ElementType, Node};
    /// # use pyrucast::containers::finite_element_space::FiniteElementSpace;
    /// # use pyrucast::containers::mesh::{Mesh, SubMesh};
    /// # use pyrucast::containers::model::SubModel;
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # use pyrucast::models::Physics;
    /// # let coords = Handle::new(Coords::new(3).unwrap());
    /// # let n: Vec<Node> = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    /// #     .iter().map(|p| Node::create_in(coords.clone(), p).unwrap()).collect();
    /// # let mut sm = SubMesh::new(coords.clone(), ElementType::TET4);
    /// # sm.add_cell(&n.iter().map(|x| x.id()).collect::<Vec<_>>())?;
    /// # let fes = FiniteElementSpace::lagrange1(&Mesh::from_submesh(sm))?;
    /// let air = SubModel::acoustic_fluid(fes.get(0)?)?;
    /// assert_eq!(air.physics(), &[Physics::Acoustic]);
    /// # Ok::<(), pyrucast::PyrucastError>(())
    /// ```
    pub fn acoustic_fluid(fespace: Handle<SubFiniteElementSpace>) -> Result<Self> {
        Ok(SubModel::AcousticFluid(acoustic_fluid::AcousticFluid::new(
            fespace,
        )?))
    }

    /// Fluid–structure sub-model on a zone of the wet wall, between
    /// `structure` (its displacements) and `fluid` (its potential). See
    /// [`fluid_structure::FluidStructure::new`].
    ///
    /// ```
    /// # use pyrucast::aggregate::Aggregate;
    /// # use pyrucast::atoms::{ElementType, Node};
    /// # use pyrucast::containers::finite_element_space::FiniteElementSpace;
    /// # use pyrucast::containers::mesh::{Mesh, SubMesh};
    /// # use pyrucast::containers::model::SubModel;
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # use pyrucast::models::shell::ShellFormulation;
    /// # use pyrucast::models::symmetry::MaterialSymmetry;
    /// # use pyrucast::models::Physics;
    /// # use pyrucast::ops::{mesh, model};
    /// # let coords = Handle::new(Coords::new(3).unwrap());
    /// # let n: Vec<Node> = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]
    /// #     .iter().map(|p| Node::create_in(coords.clone(), p).unwrap()).collect();
    /// # let mut sm = SubMesh::new(coords.clone(), ElementType::TRI3);
    /// # sm.add_cell(&n.iter().map(|x| x.id()).collect::<Vec<_>>())?;
    /// # let plate = Mesh::from_submesh(sm);
    /// # let air = mesh::extrude(&plate, &[0.0, 0.0, -1.0], 1, None)?;
    /// # let table = model::shell(&FiniteElementSpace::lagrange1(&plate)?,
    /// #     ShellFormulation::Kirchhoff, MaterialSymmetry::Isotropic)?;
    /// # let fluid = model::acoustic_fluid(&FiniteElementSpace::lagrange1(&air)?)?;
    /// let wall = FiniteElementSpace::lagrange1(&plate)?;
    /// let coupling = SubModel::fluid_structure(wall.get(0)?, &table, &fluid)?;
    /// assert_eq!(coupling.physics(), &[Physics::Other]);
    /// # Ok::<(), pyrucast::PyrucastError>(())
    /// ```
    pub fn fluid_structure(
        fespace: Handle<SubFiniteElementSpace>,
        structure: &Model,
        fluid: &Model,
    ) -> Result<Self> {
        Ok(SubModel::FluidStructure(
            fluid_structure::FluidStructure::new(fespace, structure, fluid)?,
        ))
    }

    /// Distributed-load sub-model on an FE subspace: `∫ φ N dΓ` into the `dual`
    /// row, the density supplied at assembly time as `phi_<dual>`. On the space
    /// of a beam, when `target` has one, `N` is the beam's own and the moments
    /// are loaded too.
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
    /// # use pyrucast::models::SubModelKind;
    /// # use pyrucast::ops::model;
    /// # let coords = Handle::new(Coords::new(2).unwrap());
    /// # let n: Vec<Node> = [[0.0, 0.0], [1.0, 0.0]]
    /// #     .iter().map(|p| Node::create_in(coords.clone(), p).unwrap()).collect();
    /// # let mut sm = SubMesh::new(coords.clone(), ElementType::SEG2);
    /// # sm.add_cell(&[n[0].id(), n[1].id()]).unwrap();
    /// # let fes = FiniteElementSpace::lagrange1(&Mesh::from_submesh(sm)).unwrap();
    /// # let zone = fes.get(0).unwrap();
    /// # let target = model::heat_conduction(&fes, MaterialSymmetry::Isotropic)?;
    /// let load = SubModel::flux(zone, &target, "q")?;
    /// assert_eq!(load.as_kind().label(), "Flux");
    /// # Ok::<(), pyrucast::PyrucastError>(())
    /// ```
    pub fn flux(
        fespace: Handle<SubFiniteElementSpace>,
        target: &Model,
        dual: &str,
    ) -> Result<Self> {
        let interpolation = fespace.read().interpolation();
        let on_beam = (interpolation.is_hermite() || interpolation.is_model_embedded())
            && target
                .into_iter()
                .any(|h| matches!(&*h.read(), SubModel::Beam(_)));
        if on_beam {
            Ok(SubModel::BeamFlux(flux::BeamFlux::new(
                fespace, target, dual,
            )?))
        } else {
            Ok(SubModel::Flux(flux::Flux::new(fespace, target, dual)?))
        }
    }

    /// Heat-conduction sub-model on an FE subspace.
    ///
    /// Material data (conductivity `"k"`, …) is supplied separately at
    /// assembly time via [`crate::ops::matrix::stiffness`], keeping
    /// the model immutable and material-independent. `symmetry` selects the
    /// conductivity it reads: the scalar `k`, or — orthotropic, anisotropic —
    /// its constants **and its axes**, see [`crate::models::symmetry`]. See
    /// [`ScalarDiffusion::new`].
    ///
    /// ```
    /// # use pyrucast::aggregate::Aggregate;
    /// # use pyrucast::atoms::{ElementType, Node};
    /// # use pyrucast::containers::finite_element_space::FiniteElementSpace;
    /// # use pyrucast::containers::mesh::{Mesh, SubMesh};
    /// # use pyrucast::containers::model::{Model, SubModel};
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # use pyrucast::models::tensor::Kinematics;
    /// # use pyrucast::models::symmetry::MaterialSymmetry;
    /// # use pyrucast::models::{Physics, RelationSense};
    /// # use pyrucast::ops::mesh;
    /// # let coords = Handle::new(Coords::new(2).unwrap());
    /// # let n: Vec<Node> = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]
    /// #     .iter().map(|p| Node::create_in(coords.clone(), p).unwrap()).collect();
    /// # let mut sm = SubMesh::new(coords.clone(), ElementType::TRI3);
    /// # sm.add_cell(&[n[0].id(), n[1].id(), n[2].id()]).unwrap();
    /// # let body = Mesh::from_submesh(sm);
    /// # let fes = FiniteElementSpace::lagrange1(&body).unwrap();
    /// # let target = pyrucast::ops::model::heat_conduction(&fes, MaterialSymmetry::Isotropic).unwrap();
    /// # let zone = fes.get(0).unwrap();
    /// # let imposed = mesh::poi1_from_nodes(&n[..1]).unwrap();
    /// let m = SubModel::heat_conduction(zone.clone(), MaterialSymmetry::Isotropic)?;
    /// // The material does not enter here: the model stays immutable and matterless.
    /// assert_eq!(m.material_components(), Some(vec!["k".to_string()]));
    /// // An orthotropic conductivity carries its constants **and its axes** in
    /// // the material field — hence a wider material contract.
    /// let ortho = SubModel::heat_conduction(zone.clone(), MaterialSymmetry::Orthotropic)?;
    /// assert!(ortho.material_components().unwrap().len() > 1);
    /// # Ok::<(), pyrucast::PyrucastError>(())
    /// ```
    pub fn heat_conduction(
        fespace: Handle<SubFiniteElementSpace>,
        symmetry: MaterialSymmetry,
    ) -> Result<Self> {
        Ok(SubModel::ScalarDiffusion(ScalarDiffusion::new(
            fespace,
            symmetry,
            Quantity::Heat,
        )?))
    }

    /// Surface exchange with an imposed ambient (Robin / film) on a boundary FE
    /// subspace, on the variables given.
    ///
    /// Naming the bulk physics' own DOFs is what makes the boundary term couple
    /// straight into it — `["T"]` beside a conduction, `["c_H2"]` beside a
    /// diffusion, the displacements for an elastic foundation. `target` is the
    /// model declaring those variables; it gives each its dual row, and the
    /// exchange its nature. The coefficients `h_<primal>` **and** the ambients
    /// `a_ext_<primal>` are supplied at assembly time, in the material: the
    /// exchange goes into the matrix, the ambient term `h·a_ext ∫N_i dΓ` comes
    /// out of [`crate::ops::node_field::external_forces()`].
    /// See [`boundary_transfer::BoundaryTransfer::new`].
    ///
    /// ```
    /// # use pyrucast::aggregate::Aggregate;
    /// # use pyrucast::atoms::{ElementType, Node};
    /// # use pyrucast::containers::finite_element_space::FiniteElementSpace;
    /// # use pyrucast::containers::mesh::{Mesh, SubMesh};
    /// # use pyrucast::containers::model::{Model, SubModel};
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # use pyrucast::models::tensor::Kinematics;
    /// # use pyrucast::models::symmetry::MaterialSymmetry;
    /// # use pyrucast::models::{Physics, RelationSense};
    /// # use pyrucast::ops::mesh;
    /// # let coords = Handle::new(Coords::new(2).unwrap());
    /// # let n: Vec<Node> = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]
    /// #     .iter().map(|p| Node::create_in(coords.clone(), p).unwrap()).collect();
    /// # let mut sm = SubMesh::new(coords.clone(), ElementType::TRI3);
    /// # sm.add_cell(&[n[0].id(), n[1].id(), n[2].id()]).unwrap();
    /// # let body = Mesh::from_submesh(sm);
    /// # let fes = FiniteElementSpace::lagrange1(&body).unwrap();
    /// # let target = pyrucast::ops::model::heat_conduction(&fes, MaterialSymmetry::Isotropic).unwrap();
    /// # let zone = fes.get(0).unwrap();
    /// # let imposed = mesh::poi1_from_nodes(&n[..1]).unwrap();
    /// # let mut boundary = SubMesh::new(coords.clone(), ElementType::SEG2);
    /// # boundary.add_cell(&[n[0].id(), n[1].id()])?;
    /// # let boundary_fes = FiniteElementSpace::lagrange1(&Mesh::from_submesh(boundary))?;
    /// // Naming the volumetric physics' DOFs is what makes the boundary term
    /// // couple straight into it.
    /// let m = SubModel::boundary_transfer(boundary_fes.get(0)?, &target, vec!["T".into()])?;
    /// assert_eq!(m.primal_vars(), vec!["T".to_string()]);
    /// assert!(m.material_components().unwrap().contains(&"h_T".to_string()));
    /// # Ok::<(), pyrucast::PyrucastError>(())
    /// ```
    pub fn boundary_transfer(
        fespace: Handle<SubFiniteElementSpace>,
        target: &Model,
        variables: Vec<String>,
    ) -> Result<Self> {
        Ok(SubModel::BoundaryTransfer(
            boundary_transfer::BoundaryTransfer::new(fespace, target, variables)?,
        ))
    }

    /// Truss / bar sub-model on a `SEG2` FE subspace, its law reading the
    /// `strain_measure` (`linear`, or `green_lagrange` in large displacements).
    /// Material data (`E`, `A`) is supplied at assembly time. See
    /// [`truss::Truss::new`].
    ///
    /// ```
    /// # use pyrucast::aggregate::Aggregate;
    /// # use pyrucast::atoms::{ElementType, Node};
    /// # use pyrucast::containers::finite_element_space::FiniteElementSpace;
    /// # use pyrucast::containers::mesh::{Mesh, SubMesh};
    /// # use pyrucast::containers::model::{Model, SubModel};
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # use pyrucast::models::tensor::Kinematics;
    /// # use pyrucast::models::symmetry::MaterialSymmetry;
    /// # use pyrucast::models::{Physics, RelationSense};
    /// # use pyrucast::ops::mesh;
    /// # let coords = Handle::new(Coords::new(2).unwrap());
    /// # let n: Vec<Node> = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]
    /// #     .iter().map(|p| Node::create_in(coords.clone(), p).unwrap()).collect();
    /// # let mut sm = SubMesh::new(coords.clone(), ElementType::TRI3);
    /// # sm.add_cell(&[n[0].id(), n[1].id(), n[2].id()]).unwrap();
    /// # let body = Mesh::from_submesh(sm);
    /// # let fes = FiniteElementSpace::lagrange1(&body).unwrap();
    /// # let target = pyrucast::ops::model::heat_conduction(&fes, MaterialSymmetry::Isotropic).unwrap();
    /// # let zone = fes.get(0).unwrap();
    /// # let imposed = mesh::poi1_from_nodes(&n[..1]).unwrap();
    /// # let mut b = SubMesh::new(coords.clone(), ElementType::SEG2);
    /// # b.add_cell(&[n[0].id(), n[1].id()])?;
    /// # let bars = FiniteElementSpace::lagrange1(&Mesh::from_submesh(b))?;
    /// # use pyrucast::ops::element_field::StrainMeasure;
    /// let m = SubModel::truss(bars.get(0)?, StrainMeasure::Linear)?;
    /// assert_eq!(m.material_components(), Some(vec!["E".to_string(), "A".to_string()]));
    /// # Ok::<(), pyrucast::PyrucastError>(())
    /// ```
    pub fn truss(
        fespace: Handle<SubFiniteElementSpace>,
        strain_measure: StrainMeasure,
    ) -> Result<Self> {
        Ok(SubModel::Truss(truss::Truss::new(fespace, strain_measure)?))
    }

    /// Linear-elasticity sub-model on an FE subspace, with the given 2-D/3-D
    /// `kinematics`. `symmetry` selects the material it reads: `E`, `nu`, or —
    /// orthotropic, anisotropic — its constants **and its axes**, see
    /// [`crate::models::symmetry`] for the contracts. `strain_measure` is the strain
    /// the law reads, and names the stress it writes. Material data is supplied
    /// at assembly time. See [`Continuum::new`].
    ///
    /// ```
    /// # use pyrucast::ops::element_field::StrainMeasure;
    /// # use pyrucast::aggregate::Aggregate;
    /// # use pyrucast::atoms::{ElementType, Node};
    /// # use pyrucast::containers::finite_element_space::FiniteElementSpace;
    /// # use pyrucast::containers::mesh::{Mesh, SubMesh};
    /// # use pyrucast::containers::model::{Model, SubModel};
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # use pyrucast::models::tensor::Kinematics;
    /// # use pyrucast::models::symmetry::MaterialSymmetry;
    /// # use pyrucast::models::{Physics, RelationSense};
    /// # use pyrucast::ops::mesh;
    /// # let coords = Handle::new(Coords::new(2).unwrap());
    /// # let n: Vec<Node> = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]
    /// #     .iter().map(|p| Node::create_in(coords.clone(), p).unwrap()).collect();
    /// # let mut sm = SubMesh::new(coords.clone(), ElementType::TRI3);
    /// # sm.add_cell(&[n[0].id(), n[1].id(), n[2].id()]).unwrap();
    /// # let body = Mesh::from_submesh(sm);
    /// # let fes = FiniteElementSpace::lagrange1(&body).unwrap();
    /// # let target = pyrucast::ops::model::heat_conduction(&fes, MaterialSymmetry::Isotropic).unwrap();
    /// # let zone = fes.get(0).unwrap();
    /// # let imposed = mesh::poi1_from_nodes(&n[..1]).unwrap();
    /// let m = SubModel::elasticity(
    ///     zone.clone(), Kinematics::PlaneStress, MaterialSymmetry::Isotropic,
    ///     StrainMeasure::Linear)?;
    /// assert_eq!(m.primal_vars(), vec!["u_x".to_string(), "u_y".to_string()]);
    /// assert_eq!(m.dual_vars(), vec!["f_x".to_string(), "f_y".to_string()]);
    /// assert_eq!(m.material_components().unwrap(), ["E", "nu"]);
    /// // Thermal expansion is **optional**: without `alpha`, the model assembles
    /// // without it.
    /// assert!(m.optional_material_components().contains(&"alpha"));
    /// // Orthotropic: the per-direction moduli and the material axes, all
    /// // carried by the material field.
    /// let ortho = SubModel::elasticity(
    ///     zone.clone(), Kinematics::PlaneStress, MaterialSymmetry::Orthotropic,
    ///     StrainMeasure::Linear)?;
    /// assert!(ortho.material_components().unwrap().len() > 2);
    /// # Ok::<(), pyrucast::PyrucastError>(())
    /// ```
    pub fn elasticity(
        fespace: Handle<SubFiniteElementSpace>,
        kinematics: Kinematics,
        symmetry: MaterialSymmetry,
        strain_measure: StrainMeasure,
    ) -> Result<Self> {
        let law = Law::Elastic(ElasticLaw::Linear);
        Ok(SubModel::Continuum(Continuum::new(
            fespace,
            kinematics,
            strain_measure,
            symmetry,
            law,
        )?))
    }

    /// Fickian-diffusion sub-model on an FE subspace (primal `c`, dual `j`).
    /// `symmetry` selects the diffusivity it reads: `D`, or — orthotropic,
    /// anisotropic — its constants **and its axes**, exactly as
    /// [`Self::heat_conduction`] does; see [`crate::models::symmetry`]. Material
    /// data is supplied at assembly time. See [`ScalarDiffusion::new`].
    ///
    /// ```
    /// # use pyrucast::aggregate::Aggregate;
    /// # use pyrucast::atoms::{ElementType, Node};
    /// # use pyrucast::containers::finite_element_space::FiniteElementSpace;
    /// # use pyrucast::containers::mesh::{Mesh, SubMesh};
    /// # use pyrucast::containers::model::{Model, SubModel};
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # use pyrucast::models::tensor::Kinematics;
    /// # use pyrucast::models::symmetry::MaterialSymmetry;
    /// # use pyrucast::models::{Physics, RelationSense};
    /// # use pyrucast::ops::mesh;
    /// # let coords = Handle::new(Coords::new(2).unwrap());
    /// # let n: Vec<Node> = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]
    /// #     .iter().map(|p| Node::create_in(coords.clone(), p).unwrap()).collect();
    /// # let mut sm = SubMesh::new(coords.clone(), ElementType::TRI3);
    /// # sm.add_cell(&[n[0].id(), n[1].id(), n[2].id()]).unwrap();
    /// # let body = Mesh::from_submesh(sm);
    /// # let fes = FiniteElementSpace::lagrange1(&body).unwrap();
    /// # let target = pyrucast::ops::model::heat_conduction(&fes, MaterialSymmetry::Isotropic).unwrap();
    /// # let zone = fes.get(0).unwrap();
    /// # let imposed = mesh::poi1_from_nodes(&n[..1]).unwrap();
    /// // The species names the variables: one diffusion per transported species.
    /// let m = SubModel::fick(zone.clone(), "H2", MaterialSymmetry::Isotropic)?;
    /// assert_eq!(m.primal_vars(), vec!["c_H2".to_string()]);
    /// assert_eq!(m.dual_vars(), vec!["j_H2".to_string()]);
    /// let ortho = SubModel::fick(zone.clone(), "H2", MaterialSymmetry::Orthotropic)?;
    /// assert_eq!(ortho.physics(), &[Physics::Diffusion]);
    /// # Ok::<(), pyrucast::PyrucastError>(())
    /// ```
    pub fn fick(
        fespace: Handle<SubFiniteElementSpace>,
        species: &str,
        symmetry: MaterialSymmetry,
    ) -> Result<Self> {
        Ok(SubModel::ScalarDiffusion(ScalarDiffusion::new(
            fespace,
            symmetry,
            Quantity::Species(species.to_string()),
        )?))
    }

    /// Radiation-to-infinity sub-model on a **boundary** FE subspace —
    /// `q·n = σε(T⁴ − T_∞⁴)`. Same DOFs (`"T"`/`"q"`) as
    /// [`Self::heat_conduction`], so it couples straight into the conduction
    /// stiffness — `target`, which must assemble them. Material (`emis`,
    /// `T_inf`, optionally `sigma`) is supplied at assembly time. See
    /// [`radiation::Radiation::new`].
    ///
    /// ```
    /// # use pyrucast::aggregate::Aggregate;
    /// # use pyrucast::atoms::{ElementType, Node};
    /// # use pyrucast::containers::finite_element_space::FiniteElementSpace;
    /// # use pyrucast::containers::mesh::{Mesh, SubMesh};
    /// # use pyrucast::containers::model::{Model, SubModel};
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # use pyrucast::models::tensor::Kinematics;
    /// # use pyrucast::models::symmetry::MaterialSymmetry;
    /// # use pyrucast::models::{Physics, RelationSense};
    /// # use pyrucast::ops::mesh;
    /// # let coords = Handle::new(Coords::new(2).unwrap());
    /// # let n: Vec<Node> = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]
    /// #     .iter().map(|p| Node::create_in(coords.clone(), p).unwrap()).collect();
    /// # let mut sm = SubMesh::new(coords.clone(), ElementType::TRI3);
    /// # sm.add_cell(&[n[0].id(), n[1].id(), n[2].id()]).unwrap();
    /// # let body = Mesh::from_submesh(sm);
    /// # let fes = FiniteElementSpace::lagrange1(&body).unwrap();
    /// # let target = pyrucast::ops::model::heat_conduction(&fes, MaterialSymmetry::Isotropic).unwrap();
    /// # let zone = fes.get(0).unwrap();
    /// # let imposed = mesh::poi1_from_nodes(&n[..1]).unwrap();
    /// // Same DOFs as conduction: radiation couples straight into it.
    /// let m = SubModel::radiation(zone.clone(), &target)?;
    /// assert_eq!(m.primal_vars(), vec!["T".to_string()]);
    /// assert_eq!(m.dual_vars(), vec!["q".to_string()]);
    /// # Ok::<(), pyrucast::PyrucastError>(())
    /// ```
    pub fn radiation(fespace: Handle<SubFiniteElementSpace>, target: &Model) -> Result<Self> {
        Ok(SubModel::Radiation(radiation::Radiation::new(
            fespace, target,
        )?))
    }

    /// Euler-Bernoulli beam sub-model on a `SEG2` FE subspace: a [`Beam`]
    /// without shear, in the configuration read from the mesh. See
    /// [`Beam::new`].
    ///
    /// ```
    /// # use pyrucast::aggregate::Aggregate;
    /// # use pyrucast::atoms::{ElementType, Node};
    /// # use pyrucast::containers::finite_element_space::FiniteElementSpace;
    /// # use pyrucast::containers::mesh::{Mesh, SubMesh};
    /// # use pyrucast::containers::model::{Model, SubModel};
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # use pyrucast::models::tensor::Kinematics;
    /// # use pyrucast::models::symmetry::MaterialSymmetry;
    /// # use pyrucast::models::{Physics, RelationSense};
    /// # use pyrucast::ops::mesh;
    /// # let coords = Handle::new(Coords::new(2).unwrap());
    /// # let n: Vec<Node> = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]
    /// #     .iter().map(|p| Node::create_in(coords.clone(), p).unwrap()).collect();
    /// # let mut sm = SubMesh::new(coords.clone(), ElementType::TRI3);
    /// # sm.add_cell(&[n[0].id(), n[1].id(), n[2].id()]).unwrap();
    /// # let body = Mesh::from_submesh(sm);
    /// # let fes = FiniteElementSpace::lagrange1(&body).unwrap();
    /// # let target = pyrucast::ops::model::heat_conduction(&fes, MaterialSymmetry::Isotropic).unwrap();
    /// # let zone = fes.get(0).unwrap();
    /// # let imposed = mesh::poi1_from_nodes(&n[..1]).unwrap();
    /// # let mut b = SubMesh::new(coords.clone(), ElementType::SEG2);
    /// # b.add_cell(&[n[0].id(), n[1].id()])?;
    /// # use pyrucast::atoms::Interpolation;
    /// // The deflection is interpolated with cubic Hermite: a Lagrange basis
    /// // would carry an affine deflection, of identically zero curvature.
    /// let beams = FiniteElementSpace::new(&Mesh::from_submesh(b), Interpolation::Hermite3)?;
    /// let m = SubModel::bernoulli(beams.get(0)?)?;
    /// assert!(m.has_behavior());
    /// # Ok::<(), pyrucast::PyrucastError>(())
    /// ```
    pub fn bernoulli(fespace: Handle<SubFiniteElementSpace>) -> Result<Self> {
        Ok(SubModel::Beam(Beam::new(fespace, false)?))
    }

    /// Shell sub-model on a **surface** FE subspace in 3-D. See
    /// [`shell::Shell::new`].
    ///
    /// ```
    /// # use pyrucast::aggregate::Aggregate;
    /// # use pyrucast::atoms::{ElementType, Node};
    /// # use pyrucast::containers::finite_element_space::FiniteElementSpace;
    /// # use pyrucast::containers::mesh::{Mesh, SubMesh};
    /// # use pyrucast::containers::model::SubModel;
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # use pyrucast::models::shell::ShellFormulation;
    /// # use pyrucast::models::Physics;
    /// // A shell lives on a surface **embedded in 3-D space**.
    /// # let coords = Handle::new(Coords::new(3).unwrap());
    /// # let n: Vec<Node> = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]
    /// #     .iter().map(|p| Node::create_in(coords.clone(), p).unwrap()).collect();
    /// # let mut sm = SubMesh::new(coords.clone(), ElementType::TRI3);
    /// # sm.add_cell(&[n[0].id(), n[1].id(), n[2].id()])?;
    /// # let fes = FiniteElementSpace::lagrange1(&Mesh::from_submesh(sm))?;
    /// # use pyrucast::models::symmetry::MaterialSymmetry;
    /// let m = SubModel::shell(fes.get(0)?, ShellFormulation::Thick, MaterialSymmetry::Isotropic)?;
    /// assert_eq!(m.physics(), &[Physics::Mechanical]);
    /// # Ok::<(), pyrucast::PyrucastError>(())
    /// ```
    pub fn shell(
        fespace: Handle<SubFiniteElementSpace>,
        formulation: shell::ShellFormulation,
        symmetry: MaterialSymmetry,
    ) -> Result<Self> {
        Ok(SubModel::Shell(shell::Shell::new(
            fespace,
            formulation,
            symmetry,
        )?))
    }

    /// Interface-exchange sub-model between two **conforming** boundary FE
    /// subspaces — `j·n = h(a₁ − a₂)` on each variable given, its dual read from
    /// `target`. The coefficients `h_<primal>` are supplied at assembly time. See
    /// [`interface_transfer::InterfaceTransfer::new`].
    ///
    /// ```
    /// # use pyrucast::aggregate::Aggregate;
    /// # use pyrucast::atoms::{ElementType, Node};
    /// # use pyrucast::containers::finite_element_space::FiniteElementSpace;
    /// # use pyrucast::containers::mesh::{Mesh, SubMesh};
    /// # use pyrucast::containers::model::{Model, SubModel};
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # use pyrucast::models::tensor::Kinematics;
    /// # use pyrucast::models::symmetry::MaterialSymmetry;
    /// # use pyrucast::models::{Physics, RelationSense};
    /// # use pyrucast::ops::mesh;
    /// # let coords = Handle::new(Coords::new(2).unwrap());
    /// # let n: Vec<Node> = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]
    /// #     .iter().map(|p| Node::create_in(coords.clone(), p).unwrap()).collect();
    /// # let mut sm = SubMesh::new(coords.clone(), ElementType::TRI3);
    /// # sm.add_cell(&[n[0].id(), n[1].id(), n[2].id()]).unwrap();
    /// # let body = Mesh::from_submesh(sm);
    /// # let fes = FiniteElementSpace::lagrange1(&body).unwrap();
    /// # let target = pyrucast::ops::model::heat_conduction(&fes, MaterialSymmetry::Isotropic).unwrap();
    /// # let zone = fes.get(0).unwrap();
    /// # let imposed = mesh::poi1_from_nodes(&n[..1]).unwrap();
    /// # let mut boundary = SubMesh::new(coords.clone(), ElementType::SEG2);
    /// # boundary.add_cell(&[n[0].id(), n[1].id()])?;
    /// # let boundary_fes = FiniteElementSpace::lagrange1(&Mesh::from_submesh(boundary))?;
    /// // Two **conforming** boundaries: here the same one, which is enough to
    /// // show the contract; in practice two facing faces.
    /// let m = SubModel::interface_transfer(
    ///     boundary_fes.get(0)?, boundary_fes.get(0)?, &target, vec!["T".into()], 1e-6)?;
    /// assert_eq!(m.primal_vars(), vec!["T".to_string()]);
    /// # Ok::<(), pyrucast::PyrucastError>(())
    /// ```
    pub fn interface_transfer(
        side_a: Handle<SubFiniteElementSpace>,
        side_b: Handle<SubFiniteElementSpace>,
        target: &Model,
        variables: Vec<String>,
        tol: f64,
    ) -> Result<Self> {
        Ok(SubModel::InterfaceTransfer(
            interface_transfer::InterfaceTransfer::new(side_a, side_b, target, variables, tol)?,
        ))
    }

    /// Elastoplasticity under the yield law `law`, on isotropic elastic
    /// constants — see [`Continuum::new`].
    /// The material each law needs is declared by
    /// [`PlasticLaw::material_components`](plasticity::law::PlasticLaw::material_components).
    ///
    /// ```
    /// # use pyrucast::aggregate::Aggregate;
    /// # use pyrucast::atoms::{ElementType, Node};
    /// # use pyrucast::containers::finite_element_space::FiniteElementSpace;
    /// # use pyrucast::containers::mesh::{Mesh, SubMesh};
    /// # use pyrucast::containers::model::{Model, SubModel};
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # use pyrucast::models::tensor::Kinematics;
    /// # use pyrucast::models::symmetry::MaterialSymmetry;
    /// # use pyrucast::models::{Physics, RelationSense};
    /// # use pyrucast::ops::mesh;
    /// # let coords = Handle::new(Coords::new(2).unwrap());
    /// # let n: Vec<Node> = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]
    /// #     .iter().map(|p| Node::create_in(coords.clone(), p).unwrap()).collect();
    /// # let mut sm = SubMesh::new(coords.clone(), ElementType::TRI3);
    /// # sm.add_cell(&[n[0].id(), n[1].id(), n[2].id()]).unwrap();
    /// # let body = Mesh::from_submesh(sm);
    /// # let fes = FiniteElementSpace::lagrange1(&body).unwrap();
    /// # let target = pyrucast::ops::model::heat_conduction(&fes, MaterialSymmetry::Isotropic).unwrap();
    /// # let zone = fes.get(0).unwrap();
    /// # let imposed = mesh::poi1_from_nodes(&n[..1]).unwrap();
    /// # use pyrucast::models::plasticity::law::PlasticLaw;
    /// // The hardening law **declares by itself** the material it requires.
    /// # use pyrucast::ops::element_field::StrainMeasure;
    /// let m = SubModel::plasticity(
    ///     zone.clone(), Kinematics::PlaneStrain, PlasticLaw::Perfect, StrainMeasure::Linear)?;
    /// assert!(m.has_behavior());
    /// // Von Mises without hardening: `sigma_y` on top of elasticity.
    /// assert_eq!(m.material_components().unwrap(), ["E", "nu", "sigma_y"]);
    /// # Ok::<(), pyrucast::PyrucastError>(())
    /// ```
    pub fn plasticity(
        fespace: Handle<SubFiniteElementSpace>,
        kinematics: Kinematics,
        law: plasticity::law::PlasticLaw,
        strain_measure: StrainMeasure,
    ) -> Result<Self> {
        Ok(SubModel::Continuum(Continuum::new(
            fespace,
            kinematics,
            strain_measure,
            MaterialSymmetry::Isotropic,
            Law::Plastic(law),
        )?))
    }

    /// Damage under the law `law` — Mazars, the tension/compression pair, or the
    /// orthotropic SiC/SiC, on isotropic elastic constants. See
    /// [`Continuum::new`].
    ///
    /// ```
    /// # use pyrucast::aggregate::Aggregate;
    /// # use pyrucast::atoms::{ElementType, Node};
    /// # use pyrucast::containers::finite_element_space::FiniteElementSpace;
    /// # use pyrucast::containers::mesh::{Mesh, SubMesh};
    /// # use pyrucast::containers::model::{Model, SubModel};
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # use pyrucast::models::tensor::Kinematics;
    /// # use pyrucast::models::symmetry::MaterialSymmetry;
    /// # use pyrucast::models::{Physics, RelationSense};
    /// # use pyrucast::ops::mesh;
    /// # let coords = Handle::new(Coords::new(2).unwrap());
    /// # let n: Vec<Node> = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]
    /// #     .iter().map(|p| Node::create_in(coords.clone(), p).unwrap()).collect();
    /// # let mut sm = SubMesh::new(coords.clone(), ElementType::TRI3);
    /// # sm.add_cell(&[n[0].id(), n[1].id(), n[2].id()]).unwrap();
    /// # let body = Mesh::from_submesh(sm);
    /// # let fes = FiniteElementSpace::lagrange1(&body).unwrap();
    /// # let target = pyrucast::ops::model::heat_conduction(&fes, MaterialSymmetry::Isotropic).unwrap();
    /// # let zone = fes.get(0).unwrap();
    /// # let imposed = mesh::poi1_from_nodes(&n[..1]).unwrap();
    /// # use pyrucast::models::damage::law::DamageLaw;
    /// # use pyrucast::ops::element_field::StrainMeasure;
    /// let m = SubModel::damage(
    ///     zone.clone(), Kinematics::PlaneStress, DamageLaw::Mazars, StrainMeasure::Linear)?;
    /// assert_eq!(m.physics(), &[Physics::Mechanical]);
    /// // Mazars reads its damage threshold on top of elasticity.
    /// assert!(m.material_components().unwrap().contains(&"eps_d0".to_string()));
    /// // Damage-TC tracks two damages, hence demands two strengths where
    /// // Mazars asks for only one.
    /// let tc = SubModel::damage(
    ///     zone.clone(), Kinematics::PlaneStress, DamageLaw::DamageTc, StrainMeasure::Linear)?;
    /// assert!(tc.material_components().unwrap().contains(&"f_t".to_string()));
    /// # Ok::<(), pyrucast::PyrucastError>(())
    /// ```
    pub fn damage(
        fespace: Handle<SubFiniteElementSpace>,
        kinematics: Kinematics,
        law: damage::law::DamageLaw,
        strain_measure: StrainMeasure,
    ) -> Result<Self> {
        Ok(SubModel::Continuum(Continuum::new(
            fespace,
            kinematics,
            strain_measure,
            MaterialSymmetry::Isotropic,
            Law::Damage(law),
        )?))
    }

    /// The law `behaviour` of the MFront library `library`, opened here — see
    /// [`MFrontLaw::load`], and [`Continuum::new`] for the rest. The symmetry of
    /// the material is the one the library declares.
    ///
    /// ```no_run
    /// # use pyrucast::containers::finite_element_space::SubFiniteElementSpace;
    /// # use pyrucast::containers::model::SubModel;
    /// # use pyrucast::handle::Handle;
    /// # use pyrucast::models::tensor::Kinematics;
    /// # use pyrucast::ops::element_field::StrainMeasure;
    /// # fn zone() -> Handle<SubFiniteElementSpace> { unimplemented!() }
    /// let m = SubModel::mfront(
    ///     zone(), Kinematics::PlaneStrain, "src/libBehaviour.so", "Norton",
    ///     StrainMeasure::Linear, false)?;
    /// assert!(m.has_behavior());
    /// # Ok::<(), pyrucast::PyrucastError>(())
    /// ```
    pub fn mfront(
        fespace: Handle<SubFiniteElementSpace>,
        kinematics: Kinematics,
        library: &str,
        behaviour: &str,
        strain_measure: StrainMeasure,
        symmetrize_tangent: bool,
    ) -> Result<Self> {
        let law = MFrontLaw::load(library, behaviour, kinematics, symmetrize_tangent)?;
        let symmetry = law.symmetry();
        Ok(SubModel::Continuum(Continuum::new(
            fespace,
            kinematics,
            strain_measure,
            symmetry,
            Law::MFront(law),
        )?))
    }

    /// Timoshenko-beam sub-model on a `SEG2` FE subspace: a [`Beam`] with
    /// shear, in the configuration read from the mesh. Material data (`E`,
    /// `I`, `G`, `A_s` in 1-D) is supplied at assembly time. See
    /// [`Beam::new`].
    ///
    /// ```
    /// # use pyrucast::aggregate::Aggregate;
    /// # use pyrucast::atoms::{ElementType, Node};
    /// # use pyrucast::containers::finite_element_space::FiniteElementSpace;
    /// # use pyrucast::containers::mesh::{Mesh, SubMesh};
    /// # use pyrucast::containers::model::{Model, SubModel};
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # use pyrucast::models::tensor::Kinematics;
    /// # use pyrucast::models::symmetry::MaterialSymmetry;
    /// # use pyrucast::models::{Physics, RelationSense};
    /// # use pyrucast::ops::mesh;
    /// # let coords = Handle::new(Coords::new(2).unwrap());
    /// # let n: Vec<Node> = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]
    /// #     .iter().map(|p| Node::create_in(coords.clone(), p).unwrap()).collect();
    /// # let mut sm = SubMesh::new(coords.clone(), ElementType::TRI3);
    /// # sm.add_cell(&[n[0].id(), n[1].id(), n[2].id()]).unwrap();
    /// # let body = Mesh::from_submesh(sm);
    /// # let fes = FiniteElementSpace::lagrange1(&body).unwrap();
    /// # let target = pyrucast::ops::model::heat_conduction(&fes, MaterialSymmetry::Isotropic).unwrap();
    /// # let zone = fes.get(0).unwrap();
    /// # let imposed = mesh::poi1_from_nodes(&n[..1]).unwrap();
    /// # let mut b = SubMesh::new(coords.clone(), ElementType::SEG2);
    /// # b.add_cell(&[n[0].id(), n[1].id()])?;
    /// # use pyrucast::atoms::Interpolation;
    /// // The exact interpolation depends on the material through
    /// // Φ = 12EI/(G·A_s·L²): it belongs to the formulation, not to the space.
    /// let beams =
    ///     FiniteElementSpace::new(&Mesh::from_submesh(b), Interpolation::ModelEmbedded)?;
    /// let m = SubModel::timoshenko(beams.get(0)?)?;
    /// assert_eq!(m.physics(), &[Physics::Mechanical]);
    /// # Ok::<(), pyrucast::PyrucastError>(())
    /// ```
    pub fn timoshenko(fespace: Handle<SubFiniteElementSpace>) -> Result<Self> {
        Ok(SubModel::Beam(Beam::new(fespace, true)?))
    }

    /// Dirichlet sub-model: enforce `variable = u_d` on the nodes of
    /// `imposed_mesh` — any mesh, its distinct nodes all zones together — one
    /// relation per node with a multiplier node of its own, and `u_d` supplied
    /// later by the user through the load `SubNodeField`.
    ///
    /// `variable` is a primal of `target`, the model being constrained; the dual
    /// row its reaction lands in is read from it (e.g. `"q"` for heat
    /// conduction, `"f_x"` for elasticity in `x`).
    /// `sense` (default equality) turns the constraint unilateral (`u ≥ u_d` /
    /// `u ≤ u_d`), solved by the active-set operator
    /// [`solve`](crate::ops::solver::solve).
    /// See [`Relations::dirichlet`].
    ///
    /// ```
    /// # use pyrucast::aggregate::Aggregate;
    /// # use pyrucast::atoms::{ElementType, Node};
    /// # use pyrucast::containers::finite_element_space::FiniteElementSpace;
    /// # use pyrucast::containers::mesh::{Mesh, SubMesh};
    /// # use pyrucast::containers::model::{Model, SubModel};
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # use pyrucast::models::tensor::Kinematics;
    /// # use pyrucast::models::symmetry::MaterialSymmetry;
    /// # use pyrucast::models::{Physics, RelationSense};
    /// # use pyrucast::ops::mesh;
    /// # let coords = Handle::new(Coords::new(2).unwrap());
    /// # let n: Vec<Node> = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]
    /// #     .iter().map(|p| Node::create_in(coords.clone(), p).unwrap()).collect();
    /// # let mut sm = SubMesh::new(coords.clone(), ElementType::TRI3);
    /// # sm.add_cell(&[n[0].id(), n[1].id(), n[2].id()]).unwrap();
    /// # let body = Mesh::from_submesh(sm);
    /// # let fes = FiniteElementSpace::lagrange1(&body).unwrap();
    /// # let imposed = mesh::poi1_from_nodes(&n[..1]).unwrap();
    /// # let target = pyrucast::ops::model::heat_conduction(&fes, MaterialSymmetry::Isotropic).unwrap();
    /// // `u_d` is not here: it is written later, at the multiplier node, in
    /// // the `imposed` component.
    /// let m = SubModel::dirichlet(
    ///     &imposed, &target, "T", RelationSense::Equality)?;
    /// assert_eq!(m.multiplier_nodes().len(), 1);
    /// // A constraint, and a thermal one: the nature of what it pins.
    /// assert_eq!(m.physics(), &[Physics::Constraint, Physics::Thermal]);
    /// # Ok::<(), pyrucast::PyrucastError>(())
    /// ```
    pub fn dirichlet(
        imposed_mesh: &Mesh,
        target: &Model,
        variable: &str,
        sense: RelationSense,
    ) -> Result<Self> {
        Ok(SubModel::Relations(Relations::dirichlet(
            imposed_mesh,
            target,
            variable,
            sense,
        )?))
    }

    /// Multi-point constraint sub-model: impose a linear relation
    /// `Σₖ aₖ·u(nodeₖ, varₖ) = g` per relation, via Lagrange multipliers.
    ///
    /// `terms` are the `(mesh, variable, coefficient)` terms, every variable a
    /// primal of `target`; each relation gets a multiplier node of its own. The
    /// right-hand side `g` is written by the user in the load field at the
    /// multiplier node's `imposed` component (default `0`). `sense` (default
    /// equality) turns the relations unilateral
    /// (`Σ aₖ·uₖ ≥ g` / `≤ g`), solved by the active-set operator
    /// [`solve`](crate::ops::solver::solve). See [`Relations::mpc`].
    ///
    /// ```
    /// # use pyrucast::aggregate::Aggregate;
    /// # use pyrucast::atoms::{ElementType, Node};
    /// # use pyrucast::containers::finite_element_space::FiniteElementSpace;
    /// # use pyrucast::containers::mesh::{Mesh, SubMesh};
    /// # use pyrucast::containers::model::{Model, SubModel};
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # use pyrucast::models::tensor::Kinematics;
    /// # use pyrucast::models::symmetry::MaterialSymmetry;
    /// # use pyrucast::models::{Physics, RelationSense};
    /// # use pyrucast::ops::mesh;
    /// # let coords = Handle::new(Coords::new(2).unwrap());
    /// # let n: Vec<Node> = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]
    /// #     .iter().map(|p| Node::create_in(coords.clone(), p).unwrap()).collect();
    /// # let mut sm = SubMesh::new(coords.clone(), ElementType::TRI3);
    /// # sm.add_cell(&[n[0].id(), n[1].id(), n[2].id()]).unwrap();
    /// # let body = Mesh::from_submesh(sm);
    /// # let fes = FiniteElementSpace::lagrange1(&body).unwrap();
    /// # let target = pyrucast::ops::model::heat_conduction(&fes, MaterialSymmetry::Isotropic).unwrap();
    /// # let imposed = mesh::poi1_from_nodes(&n[..1]).unwrap();
    /// # let a = mesh::poi1_from_nodes(&n[..1])?;
    /// # let b = mesh::poi1_from_nodes(&n[1..2])?;
    /// // A "both nodes have the same temperature" relation: the weighted sum
    /// // of the terms equals `g`, written later at the multiplier.
    /// let m = SubModel::mpc(&[(&a, "T", 1.0), (&b, "T", -1.0)], &target, RelationSense::Equality)?;
    /// assert_eq!(m.multiplier_nodes().len(), 1); // one λ per relation
    /// # Ok::<(), pyrucast::PyrucastError>(())
    /// ```
    pub fn mpc(terms: &[(&Mesh, &str, f64)], target: &Model, sense: RelationSense) -> Result<Self> {
        Ok(SubModel::Relations(Relations::mpc(terms, target, sense)?))
    }

    /// Embedded (immersed) constraint sub-model: tie each node of `immersed` to
    /// the interpolation of `host` at that node, for every primal of `target` in
    /// `variables` (e.g. `["u_x", "u_y", "u_z"]`) — a bar embedded in a volume.
    ///
    /// The coupling weights are the host shape functions at each immersed node,
    /// computed once at build by locating the node in the host; each relation —
    /// one per immersed node and variable — gets a multiplier node of its own.
    /// `tol` is the location tolerance
    /// ([`DEFAULT_TOL`](crate::models::embedded::DEFAULT_TOL) is `1e-6`). The
    /// right-hand side `g` defaults to `0` (a rigid tie). See
    /// [`Relations::embedded`].
    ///
    /// ```
    /// # use pyrucast::ops::element_field::StrainMeasure;
    /// # use pyrucast::aggregate::Aggregate;
    /// # use pyrucast::atoms::{ElementType, Node};
    /// # use pyrucast::containers::finite_element_space::FiniteElementSpace;
    /// # use pyrucast::containers::mesh::{Mesh, SubMesh};
    /// # use pyrucast::containers::model::{Model, SubModel};
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # use pyrucast::models::tensor::Kinematics;
    /// # use pyrucast::models::symmetry::MaterialSymmetry;
    /// # use pyrucast::models::{Physics, RelationSense};
    /// # use pyrucast::ops::mesh;
    /// # let coords = Handle::new(Coords::new(2).unwrap());
    /// # let n: Vec<Node> = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]
    /// #     .iter().map(|p| Node::create_in(coords.clone(), p).unwrap()).collect();
    /// # let mut sm = SubMesh::new(coords.clone(), ElementType::TRI3);
    /// # sm.add_cell(&[n[0].id(), n[1].id(), n[2].id()]).unwrap();
    /// # let body = Mesh::from_submesh(sm);
    /// # let fes = FiniteElementSpace::lagrange1(&body).unwrap();
    /// # let target = pyrucast::ops::model::elasticity(&fes, pyrucast::models::tensor::Kinematics::PlaneStress, MaterialSymmetry::Isotropic, StrainMeasure::Linear)
    ///     .unwrap();
    /// # let mut bar = SubMesh::new(coords.clone(), ElementType::SEG2);
    /// # let p: Vec<_> = [[0.25, 0.25], [0.5, 0.25]].iter()
    /// #     .map(|q| Node::create_in(coords.clone(), q).unwrap()).collect();
    /// # bar.add_cell(&[p[0].id(), p[1].id()])?;
    /// # let immersed = Mesh::from_submesh(bar);
    /// // A bar "bathed" in the volume: each immersed node is tied to the
    /// // host's interpolation at that point — the weights are the N_i, hence
    /// // coefficients that **vary from one node to the next**.
    /// let m = SubModel::embedded(
    ///     &immersed, &body, &target,
    ///     vec!["u_x".into(), "u_y".into()], pyrucast::models::embedded::DEFAULT_TOL)?;
    /// assert_eq!(m.physics(), &[Physics::Constraint, Physics::Mechanical]);
    /// # Ok::<(), pyrucast::PyrucastError>(())
    /// ```
    pub fn embedded(
        immersed: &Mesh,
        host: &Mesh,
        target: &Model,
        variables: Vec<String>,
        tol: f64,
    ) -> Result<Self> {
        Ok(SubModel::Relations(Relations::embedded(
            immersed, host, target, variables, tol,
        )?))
    }

    /// Mean-value sub-model: impose the mean of `variable` over the distinct
    /// nodes of `nodes`, `(1/N) Σᵢ u(nodeᵢ) = g`, through one Lagrange
    /// multiplier. `variable` is a primal of `target`; `sense` (default
    /// equality) turns the relation unilateral. See [`Relations::mean_value`].
    ///
    /// ```
    /// # use pyrucast::atoms::{ElementType, Node};
    /// # use pyrucast::containers::finite_element_space::FiniteElementSpace;
    /// # use pyrucast::containers::mesh::{Mesh, SubMesh};
    /// # use pyrucast::containers::model::SubModel;
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # use pyrucast::models::symmetry::MaterialSymmetry;
    /// # use pyrucast::models::{Physics, RelationSense};
    /// # let coords = Handle::new(Coords::new(2).unwrap());
    /// # let n: Vec<Node> = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]
    /// #     .iter().map(|p| Node::create_in(coords.clone(), p).unwrap()).collect();
    /// # let mut sm = SubMesh::new(coords.clone(), ElementType::TRI3);
    /// # sm.add_cell(&[n[0].id(), n[1].id(), n[2].id()]).unwrap();
    /// # let body = Mesh::from_submesh(sm);
    /// # let fes = FiniteElementSpace::lagrange1(&body).unwrap();
    /// # let target = pyrucast::ops::model::heat_conduction(&fes, MaterialSymmetry::Isotropic).unwrap();
    /// // The mean temperature of the triangle: one relation, one multiplier.
    /// let m = SubModel::mean_value(&body, &target, "T", RelationSense::Equality)?;
    /// assert_eq!(m.multiplier_nodes().len(), 1);
    /// assert_eq!(m.physics(), &[Physics::Constraint, Physics::Thermal]);
    /// # Ok::<(), pyrucast::PyrucastError>(())
    /// ```
    pub fn mean_value(
        nodes: &Mesh,
        target: &Model,
        variable: &str,
        sense: RelationSense,
    ) -> Result<Self> {
        Ok(SubModel::Relations(Relations::mean_value(
            nodes, target, variable, sense,
        )?))
    }

    /// Node-to-surface contact sub-model: prevent the nodes of `slave` from
    /// penetrating the oriented `master` surface mesh — one **unilateral**
    /// relation (`≥`) per slave node, paired at build with its closest master
    /// facet ([`crate::ops::geom::project_points`]).
    ///
    /// The facet normal couples the displacements of `target`, one per space
    /// dimension in ambient order (`u_x`, `u_y`, and `u_z` in 3-D), each dual
    /// row read from `target`; `smooth_normals` directs it along the normal
    /// smoothed at the master nodes rather than the facet's own. Solve with
    /// [`solve`](crate::ops::solver::solve); its `−g₀` right-hand side is a
    /// load it carries ([`external_forces`](crate::ops::node_field::external_forces())). See
    /// [`contact::Contact::new`].
    ///
    /// ```
    /// # use pyrucast::ops::element_field::StrainMeasure;
    /// # use pyrucast::aggregate::Aggregate;
    /// # use pyrucast::atoms::{ElementType, Node};
    /// # use pyrucast::containers::finite_element_space::FiniteElementSpace;
    /// # use pyrucast::containers::mesh::{Mesh, SubMesh};
    /// # use pyrucast::containers::model::{Model, SubModel};
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # use pyrucast::models::tensor::Kinematics;
    /// # use pyrucast::models::symmetry::MaterialSymmetry;
    /// # use pyrucast::models::{Physics, RelationSense};
    /// # use pyrucast::ops::mesh;
    /// # let coords = Handle::new(Coords::new(2).unwrap());
    /// # let n: Vec<Node> = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]
    /// #     .iter().map(|p| Node::create_in(coords.clone(), p).unwrap()).collect();
    /// # let mut sm = SubMesh::new(coords.clone(), ElementType::TRI3);
    /// # sm.add_cell(&[n[0].id(), n[1].id(), n[2].id()]).unwrap();
    /// # let body = Mesh::from_submesh(sm);
    /// # let fes = FiniteElementSpace::lagrange1(&body).unwrap();
    /// # let target = pyrucast::ops::model::elasticity(&fes, pyrucast::models::tensor::Kinematics::PlaneStress, MaterialSymmetry::Isotropic, StrainMeasure::Linear)
    ///     .unwrap();
    /// # let mut facet = SubMesh::new(coords.clone(), ElementType::SEG2);
    /// # facet.add_cell(&[n[0].id(), n[1].id()])?;
    /// # let master = Mesh::from_submesh(facet);
    /// # let slave = mesh::poi1_from_nodes(&n[2..3])?;
    /// // One **unilateral** relation per slave node, paired with its nearest
    /// // master facet as soon as it is built.
    /// let m = SubModel::contact(&slave, &master, &target, false)?;
    /// assert_eq!(m.multiplier_nodes().len(), 1);
    /// # Ok::<(), pyrucast::PyrucastError>(())
    /// ```
    pub fn contact(
        slave: &Mesh,
        master: &Mesh,
        target: &Model,
        smooth_normals: bool,
    ) -> Result<Self> {
        Ok(SubModel::Contact(contact::Contact::new(
            slave,
            master,
            target,
            smooth_normals,
        )?))
    }

    /// The dual (residual) variable conjugate to a primal `variable`, by the
    /// positional pairing `primal_vars[i] ↔ dual_vars[i]` this sub-model
    /// declares, or `None` if it declares no such primal. A helper for writing
    /// an MPC: `dual_of("u_x") == Some("f_x")`.
    ///
    /// ```
    /// # use pyrucast::ops::element_field::StrainMeasure;
    /// # use pyrucast::aggregate::Aggregate;
    /// # use pyrucast::atoms::{ElementType, Node};
    /// # use pyrucast::containers::finite_element_space::FiniteElementSpace;
    /// # use pyrucast::containers::mesh::{Mesh, SubMesh};
    /// # use pyrucast::containers::model::{Model, SubModel};
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # use pyrucast::models::tensor::Kinematics;
    /// # use pyrucast::models::symmetry::MaterialSymmetry;
    /// # use pyrucast::models::{Physics, RelationSense};
    /// # use pyrucast::ops::mesh;
    /// # let coords = Handle::new(Coords::new(2).unwrap());
    /// # let n: Vec<Node> = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]
    /// #     .iter().map(|p| Node::create_in(coords.clone(), p).unwrap()).collect();
    /// # let mut sm = SubMesh::new(coords.clone(), ElementType::TRI3);
    /// # sm.add_cell(&[n[0].id(), n[1].id(), n[2].id()]).unwrap();
    /// # let body = Mesh::from_submesh(sm);
    /// # let fes = FiniteElementSpace::lagrange1(&body).unwrap();
    /// # let target = pyrucast::ops::model::heat_conduction(&fes, MaterialSymmetry::Isotropic).unwrap();
    /// # let zone = fes.get(0).unwrap();
    /// # let imposed = mesh::poi1_from_nodes(&n[..1]).unwrap();
    /// let m = SubModel::elasticity(zone.clone(), Kinematics::PlaneStress, MaterialSymmetry::Isotropic, StrainMeasure::Linear)?;
    /// // The pairing is **positional**: primal_vars[i] ↔ dual_vars[i].
    /// assert_eq!(m.dual_of("u_x"), Some("f_x".into()));
    /// assert_eq!(m.dual_of("T"), None);
    /// # Ok::<(), pyrucast::PyrucastError>(())
    /// ```
    pub fn dual_of(&self, variable: &str) -> Option<String> {
        let kind = self.as_kind();
        let position = kind.primal_vars().iter().position(|p| p == variable)?;
        kind.dual_vars().get(position).cloned()
    }

    /// Multiplier node ids introduced by this sub-model — one per relation.
    /// Non-empty only for the constraints; empty for the other physics.
    ///
    /// Useful for the user who needs to write the imposed value `u_d` at
    /// the multiplier node's `imposed` component of the load
    /// `SubNodeField`.
    ///
    /// ```
    /// # use pyrucast::aggregate::Aggregate;
    /// # use pyrucast::atoms::{ElementType, Node};
    /// # use pyrucast::containers::finite_element_space::FiniteElementSpace;
    /// # use pyrucast::containers::mesh::{Mesh, SubMesh};
    /// # use pyrucast::containers::model::{Model, SubModel};
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # use pyrucast::models::tensor::Kinematics;
    /// # use pyrucast::models::symmetry::MaterialSymmetry;
    /// # use pyrucast::models::{Physics, RelationSense};
    /// # use pyrucast::ops::mesh;
    /// # let coords = Handle::new(Coords::new(2).unwrap());
    /// # let n: Vec<Node> = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]
    /// #     .iter().map(|p| Node::create_in(coords.clone(), p).unwrap()).collect();
    /// # let mut sm = SubMesh::new(coords.clone(), ElementType::TRI3);
    /// # sm.add_cell(&[n[0].id(), n[1].id(), n[2].id()]).unwrap();
    /// # let body = Mesh::from_submesh(sm);
    /// # let fes = FiniteElementSpace::lagrange1(&body).unwrap();
    /// # let zone = fes.get(0).unwrap();
    /// # let imposed = mesh::poi1_from_nodes(&n[..1]).unwrap();
    /// # let target = pyrucast::ops::model::heat_conduction(&fes, MaterialSymmetry::Isotropic).unwrap();
    /// let d = SubModel::dirichlet(
    ///     &imposed, &target, "T", RelationSense::Equality)?;
    /// assert_eq!(d.multiplier_nodes().len(), 1);
    /// // Empty for a volumetric physics: it introduces no multiplier.
    /// assert!(SubModel::heat_conduction(zone.clone(), MaterialSymmetry::Isotropic)?.multiplier_nodes().is_empty());
    /// # Ok::<(), pyrucast::PyrucastError>(())
    /// ```
    pub fn multiplier_nodes(&self) -> Vec<NodeId> {
        self.multiplier_mesh()
            .into_iter()
            .flat_map(|sm| sm.read().connectivity().to_vec())
            .collect()
    }

    /// POI1 [`Mesh`] of the multiplier nodes: the one zone of the relations,
    /// shared, not copied. Empty for a sub-model with no relations.
    ///
    /// This is the user-facing handle to the multiplier nodes: build a load
    /// [`crate::containers::node_field::SubNodeField`] on it to impose the
    /// constrained values.
    ///
    /// ```
    /// # use pyrucast::aggregate::Aggregate;
    /// # use pyrucast::atoms::{ElementType, Node};
    /// # use pyrucast::containers::finite_element_space::FiniteElementSpace;
    /// # use pyrucast::containers::mesh::{Mesh, SubMesh};
    /// # use pyrucast::containers::model::{Model, SubModel};
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # use pyrucast::models::tensor::Kinematics;
    /// # use pyrucast::models::symmetry::MaterialSymmetry;
    /// # use pyrucast::models::{Physics, RelationSense};
    /// # use pyrucast::ops::mesh;
    /// # let coords = Handle::new(Coords::new(2).unwrap());
    /// # let n: Vec<Node> = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]
    /// #     .iter().map(|p| Node::create_in(coords.clone(), p).unwrap()).collect();
    /// # let mut sm = SubMesh::new(coords.clone(), ElementType::TRI3);
    /// # sm.add_cell(&[n[0].id(), n[1].id(), n[2].id()]).unwrap();
    /// # let body = Mesh::from_submesh(sm);
    /// # let fes = FiniteElementSpace::lagrange1(&body).unwrap();
    /// # let zone = fes.get(0).unwrap();
    /// # let imposed = mesh::poi1_from_nodes(&n[..1]).unwrap();
    /// # let target = pyrucast::ops::model::heat_conduction(&fes, MaterialSymmetry::Isotropic).unwrap();
    /// let d = SubModel::dirichlet(
    ///     &imposed, &target, "T", RelationSense::Equality)?;
    /// // The **shared** POI1 mesh — not a copy: it is the handle on which to
    /// // build the load field.
    /// assert!(d.multiplier_mesh().node(0, 0, 0).is_ok());
    /// # Ok::<(), pyrucast::PyrucastError>(())
    /// ```
    pub fn multiplier_mesh(&self) -> Mesh {
        self.as_kind()
            .relations()
            .map_or_else(Mesh::empty, Relations::multiplier_mesh)
    }

    /// Build the constraint load (right-hand side) for this sub-model from a set
    /// of `(constrained_node, g)` pairs — the helper that spares the user from
    /// rebuilding the multiplier mesh and remembering the imposed-value
    /// component name by hand.
    ///
    /// Returns a fresh [`NodeField`] over **this constraint's multiplier nodes**,
    /// carrying the single component every constraint uses as its
    /// imposed-value slot, [`IMPOSED`](crate::models::IMPOSED). Every
    /// multiplier node is present; each cited
    /// relation gets its `g`, the others default to `0`. Union it into the global
    /// load with `|` (`load | constraint_rhs`).
    ///
    /// A node **keys the relation it belongs to**: for `dirichlet` the single
    /// constrained node, for `mpc` any of the relation's term nodes, for
    /// `mean_value` any node of the set. The method looks up that relation's
    /// index and writes `g` through
    /// [`constraint_rhs_by_index`](Self::constraint_rhs_by_index), which is
    /// also the way when a node is in several relations (node keying is
    /// ambiguous there).
    ///
    /// Errors when `self` is not a constraint, when a cited node is constrained
    /// by none of its relations, when a node keys **several** relations (node
    /// keying is ambiguous there), or when two cited nodes key the *same*
    /// relation with conflicting values.
    ///
    /// ```
    /// # use pyrucast::aggregate::Aggregate;
    /// # use pyrucast::atoms::{ElementType, Node};
    /// # use pyrucast::containers::finite_element_space::FiniteElementSpace;
    /// # use pyrucast::containers::mesh::{Mesh, SubMesh};
    /// # use pyrucast::containers::model::{Model, SubModel};
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # use pyrucast::models::tensor::Kinematics;
    /// # use pyrucast::models::symmetry::MaterialSymmetry;
    /// # use pyrucast::models::{Physics, RelationSense};
    /// # use pyrucast::ops::mesh;
    /// # let coords = Handle::new(Coords::new(2).unwrap());
    /// # let n: Vec<Node> = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]
    /// #     .iter().map(|p| Node::create_in(coords.clone(), p).unwrap()).collect();
    /// # let mut sm = SubMesh::new(coords.clone(), ElementType::TRI3);
    /// # sm.add_cell(&[n[0].id(), n[1].id(), n[2].id()]).unwrap();
    /// # let body = Mesh::from_submesh(sm);
    /// # let fes = FiniteElementSpace::lagrange1(&body).unwrap();
    /// # let imposed = mesh::poi1_from_nodes(&n[..1]).unwrap();
    /// # use pyrucast::containers::field::SubField;
    /// # let target = pyrucast::ops::model::heat_conduction(&fes, MaterialSymmetry::Isotropic).unwrap();
    /// let d = SubModel::dirichlet(
    ///     &imposed, &target, "T", RelationSense::Equality)?;
    /// // One names the **constrained** node; the method finds its multiplier
    /// // and writes the value there, under the right component name.
    /// let rhs = d.constraint_rhs(&[(n[0].id(), 100.0)])?;
    /// assert_eq!(rhs.get(0)?.read().components(), &["imposed".to_string()]);
    /// # Ok::<(), pyrucast::PyrucastError>(())
    /// ```
    pub fn constraint_rhs(&self, imposed: &[(NodeId, f64)]) -> Result<NodeField> {
        let relations = self.relations()?;
        // Each term node → the index of its relation, `None` as soon as it is
        // in two *distinct* relations (a multi-component `embedded` node is in
        // one relation per component: ambiguous here, and the message points to
        // the by-index variant).
        let mut node_to_rel: std::collections::HashMap<NodeId, Option<usize>> =
            std::collections::HashMap::new();
        for r in 0..relations.relation_count() {
            for term in relations.relation(r) {
                node_to_rel
                    .entry(term.node)
                    .and_modify(|slot| {
                        if *slot != Some(r) {
                            *slot = None;
                        }
                    })
                    .or_insert(Some(r));
            }
        }
        let by_index = imposed
            .iter()
            .map(|&(node, g)| match node_to_rel.get(&node) {
                None => Err(PyrucastError::Message(format!(
                    "constraint_rhs: node {node} is in no relation of the {} sub-model",
                    self.as_kind().label()
                ))),
                Some(None) => Err(PyrucastError::Message(format!(
                    "constraint_rhs: node {node} is in several relations of the {} sub-model — \
                     node keying is ambiguous, use constraint_rhs_by_index",
                    self.as_kind().label()
                ))),
                Some(&Some(r)) => Ok((r, g)),
            })
            .collect::<Result<Vec<_>>>()?;
        self.constraint_rhs_by_index(&by_index)
    }

    /// Like [`constraint_rhs`](Self::constraint_rhs) but each relation is keyed
    /// by its **index** ([`Relations::relation`], `0`-based) rather than by a
    /// node — the way to reach a relation
    /// whose nodes are shared with others, where node keying would be ambiguous.
    ///
    /// `imposed` is a set of `(relation_index, g)` pairs; the returned field and
    /// the union semantics are identical to `constraint_rhs`. Errors when `self`
    /// is not a constraint, when an index is out of range, or when two pairs
    /// target the same relation with conflicting values.
    ///
    /// ```
    /// # use pyrucast::aggregate::Aggregate;
    /// # use pyrucast::atoms::{ElementType, Node};
    /// # use pyrucast::containers::finite_element_space::FiniteElementSpace;
    /// # use pyrucast::containers::mesh::{Mesh, SubMesh};
    /// # use pyrucast::containers::model::{Model, SubModel};
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # use pyrucast::models::tensor::Kinematics;
    /// # use pyrucast::models::symmetry::MaterialSymmetry;
    /// # use pyrucast::models::{Physics, RelationSense};
    /// # use pyrucast::ops::mesh;
    /// # let coords = Handle::new(Coords::new(2).unwrap());
    /// # let n: Vec<Node> = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]
    /// #     .iter().map(|p| Node::create_in(coords.clone(), p).unwrap()).collect();
    /// # let mut sm = SubMesh::new(coords.clone(), ElementType::TRI3);
    /// # sm.add_cell(&[n[0].id(), n[1].id(), n[2].id()]).unwrap();
    /// # let body = Mesh::from_submesh(sm);
    /// # let fes = FiniteElementSpace::lagrange1(&body).unwrap();
    /// # let imposed = mesh::poi1_from_nodes(&n[..1]).unwrap();
    /// # let target = pyrucast::ops::model::heat_conduction(&fes, MaterialSymmetry::Isotropic).unwrap();
    /// let d = SubModel::dirichlet(
    ///     &imposed, &target, "T", RelationSense::Equality)?;
    /// // By **relation index**: the way when one node keys several of them.
    /// let rhs = d.constraint_rhs_by_index(&[(0, 100.0)])?;
    /// assert_eq!(rhs.node_count(), 1);
    /// assert!(d.constraint_rhs_by_index(&[(7, 0.0)]).is_err());
    /// # Ok::<(), pyrucast::PyrucastError>(())
    /// ```
    pub fn constraint_rhs_by_index(&self, imposed: &[(usize, f64)]) -> Result<NodeField> {
        use crate::containers::field::SubField;
        let relations = self.relations()?;
        let mut load =
            SubNodeField::from_poi1(relations.multipliers(), vec![crate::models::IMPOSED.into()])
                .expect("the multipliers are a POI1 zone");
        // Relation `r` is held by the `r`-th node of the zone: a positional
        // write, every relation not given left at 0.
        let values = load.values_mut();
        let mut given = vec![false; values.len()];
        for &(r, g) in imposed {
            if r >= values.len() {
                return Err(PyrucastError::Message(format!(
                    "constraint_rhs_by_index: relation index {r} out of range (this \
                     constraint has {} relation(s))",
                    values.len()
                )));
            }
            if given[r] && values[r] != g {
                return Err(PyrucastError::Message(format!(
                    "constraint_rhs: conflicting values ({} and {g}) for relation {r}",
                    values[r]
                )));
            }
            values[r] = g;
            given[r] = true;
        }
        Ok(NodeField::from_sub(load))
    }

    /// The relations of this sub-model, or an error for a sub-model with none:
    /// the entry check of the `constraint_rhs*` helpers.
    fn relations(&self) -> Result<&Relations> {
        let kind = self.as_kind();
        kind.relations().ok_or_else(|| {
            PyrucastError::Message(format!(
                "constraint_rhs: sub-model {} is not a constraint (it has no multipliers)",
                kind.label()
            ))
        })
    }

    /// The FE subspace this sub-model integrates on, and reads its material
    /// on, or `None` for a sub-model with no cells to integrate (e.g.
    /// `Dirichlet`). The operators in [`crate::ops::element_field::behavior`]
    /// use it to pair the per-zone deformation field with its sub-model.
    ///
    /// ```
    /// # use pyrucast::aggregate::Aggregate;
    /// # use pyrucast::atoms::{ElementType, Node};
    /// # use pyrucast::containers::finite_element_space::FiniteElementSpace;
    /// # use pyrucast::containers::mesh::{Mesh, SubMesh};
    /// # use pyrucast::containers::model::{Model, SubModel};
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # use pyrucast::models::tensor::Kinematics;
    /// # use pyrucast::models::symmetry::MaterialSymmetry;
    /// # use pyrucast::models::{Physics, RelationSense};
    /// # use pyrucast::ops::mesh;
    /// # let coords = Handle::new(Coords::new(2).unwrap());
    /// # let n: Vec<Node> = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]
    /// #     .iter().map(|p| Node::create_in(coords.clone(), p).unwrap()).collect();
    /// # let mut sm = SubMesh::new(coords.clone(), ElementType::TRI3);
    /// # sm.add_cell(&[n[0].id(), n[1].id(), n[2].id()]).unwrap();
    /// # let body = Mesh::from_submesh(sm);
    /// # let fes = FiniteElementSpace::lagrange1(&body).unwrap();
    /// # let zone = fes.get(0).unwrap();
    /// # let imposed = mesh::poi1_from_nodes(&n[..1]).unwrap();
    /// let m = SubModel::heat_conduction(zone.clone(), MaterialSymmetry::Isotropic)?;
    /// assert!(Handle::same_object(m.fespace().unwrap(), &zone));
    /// # let target = pyrucast::ops::model::heat_conduction(&fes, MaterialSymmetry::Isotropic).unwrap();
    /// // A constraint has no matter.
    /// let d = SubModel::dirichlet(
    ///     &imposed, &target, "T", RelationSense::Equality)?;
    /// assert!(d.fespace().is_none());
    /// # Ok::<(), pyrucast::PyrucastError>(())
    /// ```
    pub fn fespace(&self) -> Option<&Handle<SubFiniteElementSpace>> {
        self.as_kind().fespace()
    }

    /// Material component names this sub-model expects, or `None` if it
    /// doesn't need material data. Thin pass-through of
    /// [`SubModelKind::material_components`].
    ///
    /// ```
    /// # use pyrucast::ops::element_field::StrainMeasure;
    /// # use pyrucast::aggregate::Aggregate;
    /// # use pyrucast::atoms::{ElementType, Node};
    /// # use pyrucast::containers::finite_element_space::FiniteElementSpace;
    /// # use pyrucast::containers::mesh::{Mesh, SubMesh};
    /// # use pyrucast::containers::model::{Model, SubModel};
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # use pyrucast::models::tensor::Kinematics;
    /// # use pyrucast::models::symmetry::MaterialSymmetry;
    /// # use pyrucast::models::{Physics, RelationSense};
    /// # use pyrucast::ops::mesh;
    /// # let coords = Handle::new(Coords::new(2).unwrap());
    /// # let n: Vec<Node> = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]
    /// #     .iter().map(|p| Node::create_in(coords.clone(), p).unwrap()).collect();
    /// # let mut sm = SubMesh::new(coords.clone(), ElementType::TRI3);
    /// # sm.add_cell(&[n[0].id(), n[1].id(), n[2].id()]).unwrap();
    /// # let body = Mesh::from_submesh(sm);
    /// # let fes = FiniteElementSpace::lagrange1(&body).unwrap();
    /// # let target = pyrucast::ops::model::heat_conduction(&fes, MaterialSymmetry::Isotropic).unwrap();
    /// # let zone = fes.get(0).unwrap();
    /// # let imposed = mesh::poi1_from_nodes(&n[..1]).unwrap();
    /// let m = SubModel::elasticity(zone.clone(), Kinematics::PlaneStress, MaterialSymmetry::Isotropic, StrainMeasure::Linear)?;
    /// assert_eq!(m.material_components(), Some(vec!["E".to_string(), "nu".to_string()]));
    /// # Ok::<(), pyrucast::PyrucastError>(())
    /// ```
    pub fn material_components(&self) -> Option<Vec<String>> {
        let kind = self.as_kind();
        kind.fespace().map(|_| kind.material_components())
    }

    /// Names of the material components the **mass** matrix of this sub-model
    /// needs, or `None` if it has none: all that
    /// [`matrix::mass`](fn@crate::ops::matrix::mass) asks of the material on its
    /// subspace.
    ///
    /// ```
    /// # use pyrucast::aggregate::Aggregate;
    /// # use pyrucast::atoms::{ElementType, Node};
    /// # use pyrucast::containers::element_field::{ElementField, SubElementField};
    /// # use pyrucast::containers::finite_element_space::FiniteElementSpace;
    /// # use pyrucast::containers::mesh::{Mesh, SubMesh};
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # use pyrucast::models::tensor::Kinematics;
    /// # use pyrucast::models::symmetry::MaterialSymmetry;
    /// # use pyrucast::ops::element_field::StrainMeasure;
    /// # use pyrucast::ops::{matrix, model};
    /// # let coords = Handle::new(Coords::new(2).unwrap());
    /// # let n: Vec<Node> = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]
    /// #     .iter().map(|p| Node::create_in(coords.clone(), p).unwrap()).collect();
    /// # let mut sm = SubMesh::new(coords.clone(), ElementType::TRI3);
    /// # sm.add_cell(&[n[0].id(), n[1].id(), n[2].id()]).unwrap();
    /// # let fes = FiniteElementSpace::lagrange1(&Mesh::from_submesh(sm)).unwrap();
    /// let solid = model::elasticity(&fes, Kinematics::PlaneStrain, MaterialSymmetry::Isotropic, StrainMeasure::Linear)?;
    /// let names = solid.get(0)?.read().mass_components().unwrap();
    /// assert_eq!(names, ["rho"]);
    /// // A field of density alone is enough: ρ × area, once per direction.
    /// let density = SubElementField::from_uniform_per_component(fes.get(0)?, names, &[2.0])?;
    /// let mass = matrix::mass(&solid, &ElementField::from_sub(density))?;
    /// let total = mass.to_dmatrix()?.sum();
    /// assert!((total - 2.0 * 0.5 * 2.0).abs() < 1e-12);
    /// # Ok::<(), pyrucast::PyrucastError>(())
    /// ```
    pub fn mass_components(&self) -> Option<Vec<String>> {
        self.as_kind().mass_components()
    }

    /// The material components the matrix of `kind` requires, then those it
    /// accepts. Errors on a physics that computes a mass without declaring what
    /// it reads.
    pub(crate) fn matrix_material(
        &self,
        kind: MatrixKind,
    ) -> Result<(Vec<String>, &'static [&'static str])> {
        let phys = self.as_kind();
        if kind != MatrixKind::Mass {
            return Ok((
                phys.material_components(),
                phys.optional_material_components(),
            ));
        }
        match phys.mass_components() {
            Some(names) => Ok((names, &[])),
            None => Err(PyrucastError::Message(format!(
                "{}: a mass matrix, but no `mass_components` to say what it reads",
                phys.label()
            ))),
        }
    }

    /// Optional material component names this sub-model accepts (never required).
    /// Thin pass-through of
    /// [`SubModelKind::optional_material_components`].
    ///
    /// ```
    /// # use pyrucast::ops::element_field::StrainMeasure;
    /// # use pyrucast::aggregate::Aggregate;
    /// # use pyrucast::atoms::{ElementType, Node};
    /// # use pyrucast::containers::finite_element_space::FiniteElementSpace;
    /// # use pyrucast::containers::mesh::{Mesh, SubMesh};
    /// # use pyrucast::containers::model::{Model, SubModel};
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # use pyrucast::models::tensor::Kinematics;
    /// # use pyrucast::models::symmetry::MaterialSymmetry;
    /// # use pyrucast::models::{Physics, RelationSense};
    /// # use pyrucast::ops::mesh;
    /// # let coords = Handle::new(Coords::new(2).unwrap());
    /// # let n: Vec<Node> = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]
    /// #     .iter().map(|p| Node::create_in(coords.clone(), p).unwrap()).collect();
    /// # let mut sm = SubMesh::new(coords.clone(), ElementType::TRI3);
    /// # sm.add_cell(&[n[0].id(), n[1].id(), n[2].id()]).unwrap();
    /// # let body = Mesh::from_submesh(sm);
    /// # let fes = FiniteElementSpace::lagrange1(&body).unwrap();
    /// # let target = pyrucast::ops::model::heat_conduction(&fes, MaterialSymmetry::Isotropic).unwrap();
    /// # let zone = fes.get(0).unwrap();
    /// # let imposed = mesh::poi1_from_nodes(&n[..1]).unwrap();
    /// // Thermal expansion is **optional**: without `alpha`, the model
    /// // assembles without it.
    /// let m = SubModel::elasticity(zone.clone(), Kinematics::PlaneStress, MaterialSymmetry::Isotropic, StrainMeasure::Linear)?;
    /// assert!(m.optional_material_components().contains(&"alpha"));
    /// # Ok::<(), pyrucast::PyrucastError>(())
    /// ```
    pub fn optional_material_components(&self) -> &'static [&'static str] {
        self.as_kind().optional_material_components()
    }

    /// Primal variable names introduced by this sub-model.
    ///
    /// ```
    /// # use pyrucast::aggregate::Aggregate;
    /// # use pyrucast::atoms::{ElementType, Node};
    /// # use pyrucast::containers::finite_element_space::FiniteElementSpace;
    /// # use pyrucast::containers::mesh::{Mesh, SubMesh};
    /// # use pyrucast::containers::model::{Model, SubModel};
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # use pyrucast::models::tensor::Kinematics;
    /// # use pyrucast::models::symmetry::MaterialSymmetry;
    /// # use pyrucast::models::{Physics, RelationSense};
    /// # use pyrucast::ops::mesh;
    /// # let coords = Handle::new(Coords::new(2).unwrap());
    /// # let n: Vec<Node> = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]
    /// #     .iter().map(|p| Node::create_in(coords.clone(), p).unwrap()).collect();
    /// # let mut sm = SubMesh::new(coords.clone(), ElementType::TRI3);
    /// # sm.add_cell(&[n[0].id(), n[1].id(), n[2].id()]).unwrap();
    /// # let body = Mesh::from_submesh(sm);
    /// # let fes = FiniteElementSpace::lagrange1(&body).unwrap();
    /// # let target = pyrucast::ops::model::heat_conduction(&fes, MaterialSymmetry::Isotropic).unwrap();
    /// # let zone = fes.get(0).unwrap();
    /// # let imposed = mesh::poi1_from_nodes(&n[..1]).unwrap();
    /// assert_eq!(SubModel::heat_conduction(zone.clone(), MaterialSymmetry::Isotropic)?.primal_vars(),
    ///            vec!["T".to_string()]);
    /// # Ok::<(), pyrucast::PyrucastError>(())
    /// ```
    pub fn primal_vars(&self) -> Vec<String> {
        self.as_kind().primal_vars()
    }

    /// Dual variable names introduced by this sub-model.
    ///
    /// ```
    /// # use pyrucast::aggregate::Aggregate;
    /// # use pyrucast::atoms::{ElementType, Node};
    /// # use pyrucast::containers::finite_element_space::FiniteElementSpace;
    /// # use pyrucast::containers::mesh::{Mesh, SubMesh};
    /// # use pyrucast::containers::model::{Model, SubModel};
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # use pyrucast::models::tensor::Kinematics;
    /// # use pyrucast::models::symmetry::MaterialSymmetry;
    /// # use pyrucast::models::{Physics, RelationSense};
    /// # use pyrucast::ops::mesh;
    /// # let coords = Handle::new(Coords::new(2).unwrap());
    /// # let n: Vec<Node> = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]
    /// #     .iter().map(|p| Node::create_in(coords.clone(), p).unwrap()).collect();
    /// # let mut sm = SubMesh::new(coords.clone(), ElementType::TRI3);
    /// # sm.add_cell(&[n[0].id(), n[1].id(), n[2].id()]).unwrap();
    /// # let body = Mesh::from_submesh(sm);
    /// # let fes = FiniteElementSpace::lagrange1(&body).unwrap();
    /// # let target = pyrucast::ops::model::heat_conduction(&fes, MaterialSymmetry::Isotropic).unwrap();
    /// # let zone = fes.get(0).unwrap();
    /// # let imposed = mesh::poi1_from_nodes(&n[..1]).unwrap();
    /// assert_eq!(SubModel::heat_conduction(zone.clone(), MaterialSymmetry::Isotropic)?.dual_vars(),
    ///            vec!["q".to_string()]);
    /// # Ok::<(), pyrucast::PyrucastError>(())
    /// ```
    pub fn dual_vars(&self) -> Vec<String> {
        self.as_kind().dual_vars()
    }

    /// This sub-model's set of [`Physics`] natures — a per-variant constant
    /// slice, or the nature read from its target at construction (one for most;
    /// several for a constraint or a coupled physics). Feeds [`Model::filter`]
    /// and travels with each assembled block onto the
    /// [`SubMatrix`](crate::containers::matrix::SubMatrix).
    ///
    /// ```
    /// # use pyrucast::aggregate::Aggregate;
    /// # use pyrucast::atoms::{ElementType, Node};
    /// # use pyrucast::containers::finite_element_space::FiniteElementSpace;
    /// # use pyrucast::containers::mesh::{Mesh, SubMesh};
    /// # use pyrucast::containers::model::{Model, SubModel};
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # use pyrucast::models::tensor::Kinematics;
    /// # use pyrucast::models::symmetry::MaterialSymmetry;
    /// # use pyrucast::models::{Physics, RelationSense};
    /// # use pyrucast::ops::mesh;
    /// # let coords = Handle::new(Coords::new(2).unwrap());
    /// # let n: Vec<Node> = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]
    /// #     .iter().map(|p| Node::create_in(coords.clone(), p).unwrap()).collect();
    /// # let mut sm = SubMesh::new(coords.clone(), ElementType::TRI3);
    /// # sm.add_cell(&[n[0].id(), n[1].id(), n[2].id()]).unwrap();
    /// # let body = Mesh::from_submesh(sm);
    /// # let fes = FiniteElementSpace::lagrange1(&body).unwrap();
    /// # let target = pyrucast::ops::model::heat_conduction(&fes, MaterialSymmetry::Isotropic).unwrap();
    /// # let zone = fes.get(0).unwrap();
    /// # let imposed = mesh::poi1_from_nodes(&n[..1]).unwrap();
    /// assert_eq!(SubModel::heat_conduction(zone.clone(), MaterialSymmetry::Isotropic)?.physics(), &[Physics::Thermal]);
    /// # Ok::<(), pyrucast::PyrucastError>(())
    /// ```
    pub fn physics(&self) -> &'static [Physics] {
        self.as_kind().physics()
    }

    /// The kind of this sub-model, named — `"Relations"`, `"Contact"`,
    /// `"Elasticity"`… The question its natures cannot answer: a contact and
    /// relations on displacements are both constraint and mechanical.
    ///
    /// ```
    /// # use pyrucast::aggregate::Aggregate;
    /// # use pyrucast::atoms::{ElementType, Node};
    /// # use pyrucast::containers::finite_element_space::FiniteElementSpace;
    /// # use pyrucast::containers::mesh::{Mesh, SubMesh};
    /// # use pyrucast::containers::model::SubModel;
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # use pyrucast::models::symmetry::MaterialSymmetry;
    /// # use pyrucast::models::RelationSense;
    /// # use pyrucast::ops::mesh;
    /// # let coords = Handle::new(Coords::new(2).unwrap());
    /// # let n: Vec<Node> = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]
    /// #     .iter().map(|p| Node::create_in(coords.clone(), p).unwrap()).collect();
    /// # let mut sm = SubMesh::new(coords.clone(), ElementType::TRI3);
    /// # sm.add_cell(&[n[0].id(), n[1].id(), n[2].id()]).unwrap();
    /// # let fes = FiniteElementSpace::lagrange1(&Mesh::from_submesh(sm)).unwrap();
    /// # let target = pyrucast::ops::model::heat_conduction(&fes, MaterialSymmetry::Isotropic).unwrap();
    /// # let imposed = mesh::poi1_from_nodes(&n[..1]).unwrap();
    /// let d = SubModel::dirichlet(&imposed, &target, "T", RelationSense::Equality)?;
    /// assert_eq!(d.label(), "Relations");
    /// # Ok::<(), pyrucast::PyrucastError>(())
    /// ```
    pub fn label(&self) -> &'static str {
        self.as_kind().label()
    }

    /// Whether this sub-model carries a constitutive behaviour that can be
    /// integrated via `integrate_behavior` from a
    /// deformation field. `true` for the physics with a law, `false` for
    /// constraints (`Dirichlet`) and for the domains without one (exchanges,
    /// flux), which integrate on a subspace but evaluate no law.
    ///
    /// ```
    /// # use pyrucast::aggregate::Aggregate;
    /// # use pyrucast::atoms::{ElementType, Node};
    /// # use pyrucast::containers::finite_element_space::FiniteElementSpace;
    /// # use pyrucast::containers::mesh::{Mesh, SubMesh};
    /// # use pyrucast::containers::model::{Model, SubModel};
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # use pyrucast::models::tensor::Kinematics;
    /// # use pyrucast::models::symmetry::MaterialSymmetry;
    /// # use pyrucast::models::{Physics, RelationSense};
    /// # use pyrucast::ops::mesh;
    /// # let coords = Handle::new(Coords::new(2).unwrap());
    /// # let n: Vec<Node> = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]
    /// #     .iter().map(|p| Node::create_in(coords.clone(), p).unwrap()).collect();
    /// # let mut sm = SubMesh::new(coords.clone(), ElementType::TRI3);
    /// # sm.add_cell(&[n[0].id(), n[1].id(), n[2].id()]).unwrap();
    /// # let body = Mesh::from_submesh(sm);
    /// # let fes = FiniteElementSpace::lagrange1(&body).unwrap();
    /// # let zone = fes.get(0).unwrap();
    /// # let imposed = mesh::poi1_from_nodes(&n[..1]).unwrap();
    /// assert!(SubModel::heat_conduction(zone.clone(), MaterialSymmetry::Isotropic)?.has_behavior());
    /// # let target = pyrucast::ops::model::heat_conduction(&fes, MaterialSymmetry::Isotropic).unwrap();
    /// let d = SubModel::dirichlet(
    ///     &imposed, &target, "T", RelationSense::Equality)?;
    /// assert!(!d.has_behavior()); // a constraint has no constitutive law
    /// # Ok::<(), pyrucast::PyrucastError>(())
    /// ```
    pub fn has_behavior(&self) -> bool {
        self.as_kind().as_behavior().is_some()
    }

    /// The `Coords` this sub-model's nodes live in: its FE subspace's for a
    /// sub-model on cells, its multipliers' for a constraint (they are minted
    /// beside the nodes they constrain).
    pub(crate) fn coords(&self) -> Handle<Coords> {
        match self.as_kind().fespace() {
            Some(fespace) => fespace.read().coords(),
            None => self
                .multiplier_mesh()
                .coords()
                .expect("a sub-model is a domain, or a constraint with a multiplier per relation"),
        }
    }

    /// Whether this sub-model's law needs the time increment — `false` for a
    /// sub-model with no behaviour at all.
    pub(crate) fn requires_dt(&self) -> bool {
        self.as_kind()
            .as_behavior()
            .is_some_and(|b| b.requires_dt())
    }

    /// The layout of this sub-model's `kind` block, or `None` if `kind` is not
    /// among its [`matrices`](crate::models::SubModelKind::matrices): the
    /// Galerkin layout — the FE subspace, the dual variables in rows, the
    /// primal ones in columns — as the physics'
    /// [`layout`](crate::models::SubModelKind::layout) adjusts it.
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
    /// # use pyrucast::models::MatrixKind;
    /// # let coords = Handle::new(Coords::new(2).unwrap());
    /// # let n: Vec<Node> = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]
    /// #     .iter().map(|p| Node::create_in(coords.clone(), p).unwrap()).collect();
    /// # let mut sm = SubMesh::new(coords.clone(), ElementType::TRI3);
    /// # sm.add_cell(&[n[0].id(), n[1].id(), n[2].id()]).unwrap();
    /// # let fes = FiniteElementSpace::lagrange1(&Mesh::from_submesh(sm)).unwrap();
    /// let volume = SubModel::heat_conduction(fes.get(0)?, MaterialSymmetry::Isotropic)?;
    /// let capacity = volume.matrix_layout(MatrixKind::Mass).unwrap();
    /// assert_eq!(capacity.dual_vars, vec!["q".to_string()]);
    /// // Conduction has no geometric stiffness.
    /// assert!(volume.matrix_layout(MatrixKind::Geometric).is_none());
    /// # Ok::<(), pyrucast::PyrucastError>(())
    /// ```
    pub fn matrix_layout(&self, kind: MatrixKind) -> Option<MatrixLayout> {
        crate::models::matrix_layout(self.as_kind(), kind)
    }

    /// Resolve this sub-model's matrix conventions against the fields it will be
    /// handed — **the upstream half of index-based reading**, and the only place
    /// a matrix kernel's component names are matched at all.
    ///
    /// The mirror of [`zone_layout`](crate::models::BehaviorRules::zone_layout).
    /// The driver calls it once per zone, before the parallel region, and
    /// hands the result to every cell.
    pub(crate) fn element_layout(
        &self,
        kind: MatrixKind,
        material: &SubElementField,
        state: Option<&SubElementField>,
    ) -> Result<ElementLayout> {
        let phys = self.as_kind();
        let (mat_names, optional) = self.matrix_material(kind)?;
        let mat_refs: Vec<&str> = mat_names.iter().map(String::as_str).collect();
        let state_names = phys.element_state_reads(kind);
        let state_refs: Vec<&str> = state_names.iter().map(String::as_str).collect();
        let state_lay = match (state, state_refs.is_empty()) {
            (_, true) => Vec::new(),
            (Some(s), false) => s.resolve_components(&state_refs, "state")?,
            // The assembler supplies a state for exactly the kinds that read
            // one; a kernel declaring reads without one is a wiring mistake,
            // caught here rather than at a Gauss point.
            (None, false) => {
                return Err(PyrucastError::Message(format!(
                    "{kind:?}: this kernel reads {state_refs:?} from the state field, \
                     and none was supplied"
                )))
            }
        };
        Ok(ElementLayout {
            material: material.resolve_components(&mat_refs, "material")?,
            optional_material: material.resolve_optional_components(optional),
            state: state_lay,
        })
    }

    /// Build and fill the stiffness block of this sub-model, the literal way:
    /// its values computed here rather than scattered into a global matrix.
    ///
    /// A single block on the stiffness layout, filled by
    /// [`element_stiffness`](crate::models::SubModelKind::element_stiffness) via
    /// [`kernel::assemble_block`](crate::models::kernel::assemble_block): the
    /// bit-for-bit reference the tests hold the computed (scatter) path to.
    #[cfg(test)]
    pub(crate) fn stiffness_blocks(
        &self,
        material: &Handle<SubElementField>,
    ) -> Result<Vec<crate::containers::matrix::SubMatrix>> {
        let phys = self.as_kind();
        let Some(layout) = self.matrix_layout(MatrixKind::Stiffness) else {
            return Err(PyrucastError::Message(format!(
                "{}: no stiffness among this sub-model's matrices",
                phys.label()
            )));
        };
        // Resolved once for the zone, before the parallel region: the closure
        // below captures the table, so no cell ever matches a component name.
        let material = material.read();
        let lay = self.element_layout(MatrixKind::Stiffness, &material, None)?;
        let support =
            crate::containers::mesh::SubMesh::to_poi1(&layout.fespaces[0].read().submesh());
        let block = crate::models::kernel::assemble_block(
            &layout.fespaces,
            &support,
            &support,
            layout.dual_vars,
            layout.primal_vars,
            layout.ordering,
            layout.symmetry,
            &material,
            None,
            |cells, m, _state, ke| phys.element_stiffness(cells, m, &lay, ke),
        )?;
        Ok(vec![block])
    }
}

impl fmt::Debug for SubModel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SubModel")
            .field("kind", &self.as_kind().label())
            .field("physics", &self.as_kind().physics())
            .finish()
    }
}

/// One line: the label, and the [`detail`](crate::models::SubModelKind::detail)
/// between parentheses when the physics gives one.
impl fmt::Display for SubModel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let kind = self.as_kind();
        match kind.detail() {
            detail if detail.is_empty() => write!(f, "SubModel<{}>", kind.label()),
            detail => write!(f, "SubModel<{}({detail})>", kind.label()),
        }
    }
}

/// The [`Display`](fmt::Display) line, then the unknowns, the support and the
/// natures covered — written here rather than in each physics: a single place,
/// and none of them can forget a line.
impl crate::dump::Dump for SubModel {
    fn render(&self, _opts: &crate::dump::DumpOptions) -> String {
        let kind = self.as_kind();
        // A load has no unknown of its own: say so rather than leave a blank.
        let names = |vars: Vec<String>| {
            if vars.is_empty() {
                "none".to_string()
            } else {
                vars.join(", ")
            }
        };
        let mut out = format!(
            "{self}\n  primal var(s): {}\n  dual var(s):   {}",
            names(kind.primal_vars()),
            names(kind.dual_vars())
        );
        if let Some(fespace) = kind.fespace() {
            let n = fespace.read().submesh().read().node_index().len();
            out.push_str(&format!("\n  support: {n} node(s)"));
        }
        out.push_str(&format!("\n  physics: {:?}", kind.physics()));
        out
    }
}

// ─── Model ─────────────────────────────────────────────────────────────────

/// Aggregate of sub-models. Produces matrices on explicit demand.
///
/// Internally a `Vec<Handle<SubModel>>` — see [`Aggregate`]. The Handle
/// refcount keeps each sub-model alive as long as any `Model` (or
/// `PySubModel`) references it; dropping the last reference triggers the
/// sub-model's `Drop` (which releases the Lagrange-multiplier nodes for
/// Dirichlet sub-models).
///
/// ```
/// # use pyrucast::aggregate::Aggregate;
/// # use pyrucast::atoms::{ElementType, Node};
/// # use pyrucast::containers::finite_element_space::FiniteElementSpace;
/// # use pyrucast::containers::mesh::{Mesh, SubMesh};
/// # use pyrucast::containers::model::{Model, SubModel};
/// # use pyrucast::coords::Coords;
/// # use pyrucast::handle::Handle;
/// # use pyrucast::models::tensor::Kinematics;
/// # use pyrucast::models::symmetry::MaterialSymmetry;
/// # use pyrucast::models::{Physics, RelationSense};
/// # use pyrucast::ops::mesh;
/// # use pyrucast::ops::model;
/// # let coords = Handle::new(Coords::new(2).unwrap());
/// # let n: Vec<Node> = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]
/// #     .iter().map(|p| Node::create_in(coords.clone(), p).unwrap()).collect();
/// # let mut sm = SubMesh::new(coords.clone(), ElementType::TRI3);
/// # sm.add_cell(&[n[0].id(), n[1].id(), n[2].id()]).unwrap();
/// # let body = Mesh::from_submesh(sm);
/// # let fes = FiniteElementSpace::lagrange1(&body).unwrap();
/// # let zone = fes.get(0).unwrap();
/// # let imposed = mesh::poi1_from_nodes(&n[..1]).unwrap();
/// # let target = pyrucast::ops::model::heat_conduction(&fes, MaterialSymmetry::Isotropic).unwrap();
/// // A model is **composed**: the physics, then the supports. Each sub-model
/// // keeps its nature, which is what lets them be found again later — the
/// // support is thermal too, being what pins the temperature.
/// let m = model::heat_conduction(&fes, MaterialSymmetry::Isotropic)?.union(
///     &model::dirichlet(&imposed, &target, "T",
///                       RelationSense::Equality)?)?;
/// assert_eq!(m.len(), 2);
/// assert_eq!(m.filter(Physics::Thermal).len(), 2);
/// assert_eq!(m.filter(Physics::Thermal).exclude(Physics::Constraint).len(), 1);
/// # Ok::<(), pyrucast::PyrucastError>(())
/// ```
#[derive(Serialize, Deserialize, Default)]
pub struct Model {
    subs: Vec<Handle<SubModel>>,
    /// Memoised global CSR sparsity, **one slot per [`MatrixKind`]** (see
    /// [`Model::matrix_pattern`]). Each kind has its own block topology (mass and
    /// stiffness may span different sub-models), hence its own sparsity. Derived
    /// state: never serialized, and cleared whenever the model changes
    /// (`add_sub` → `post_push`), since a new sub-model changes the DOF layout.
    #[serde(skip)]
    matrix_patterns: [OnceLock<Arc<AssemblyPattern>>; MatrixKind::COUNT],
}

crate::impl_aggregate!(Model, SubModel, sub_model, "sub-model(s)", {
    /// Refuse a sub-model on another `Coords` than the sub-models already
    /// there: the model's degrees of freedom are node ids, which only mean
    /// something inside one `Coords`.
    fn check_push(&self, h: &Handle<SubModel>) -> Result<()> {
        match self.subs.first() {
            Some(first) => {
                crate::coords::ensure_same_coords(&first.read().coords(), &h.read().coords())
            }
            None => Ok(()),
        }
    }
    fn post_push(&mut self) {
        // The block set changed ⇒ every cached sparsity is stale.
        self.matrix_patterns = Default::default();
    }
});
crate::impl_aggregate_dump!(Model);

impl Model {
    /// The model's [`AssemblyPattern`] for `kind`, built once and reused. On the
    /// first call `build` runs and its result is cached; later calls (same
    /// model + kind, e.g. a Newton loop re-assembling with new materials) return
    /// the cached pattern without walking the blocks again — this is what makes
    /// repeated assembly scale, the sparsity being material-independent. The
    /// cache is cleared by `add_sub` (via `post_push`).
    pub(crate) fn matrix_pattern(
        &self,
        kind: MatrixKind,
        build: impl FnOnce() -> Result<AssemblyPattern>,
    ) -> Result<Arc<AssemblyPattern>> {
        let cell = &self.matrix_patterns[kind.index()];
        if let Some(p) = cell.get() {
            return Ok(p.clone());
        }
        let p = Arc::new(build()?);
        // A concurrent first caller may have won the race; either Arc is a valid
        // pattern for this (unchanged) model, so keep whichever landed.
        let _ = cell.set(p.clone());
        Ok(p)
    }
}

impl Model {
    /// POI1 [`Mesh`] of every constraint multiplier node across the model
    /// (shares the multiplier submeshes — zero-copy). Empty for a model with no
    /// constraint. The handle to the multipliers of a constraint that minted
    /// them itself (e.g. [`embedded`](crate::ops::model::embedded()), whose multiplier mesh is
    /// internal): read the nodes or build the load field on it.
    ///
    /// ```
    /// # use pyrucast::aggregate::Aggregate;
    /// # use pyrucast::atoms::{ElementType, Node};
    /// # use pyrucast::containers::finite_element_space::FiniteElementSpace;
    /// # use pyrucast::containers::mesh::{Mesh, SubMesh};
    /// # use pyrucast::containers::model::{Model, SubModel};
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # use pyrucast::models::tensor::Kinematics;
    /// # use pyrucast::models::symmetry::MaterialSymmetry;
    /// # use pyrucast::models::{Physics, RelationSense};
    /// # use pyrucast::ops::mesh;
    /// # use pyrucast::ops::model;
    /// # let coords = Handle::new(Coords::new(2).unwrap());
    /// # let n: Vec<Node> = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]
    /// #     .iter().map(|p| Node::create_in(coords.clone(), p).unwrap()).collect();
    /// # let mut sm = SubMesh::new(coords.clone(), ElementType::TRI3);
    /// # sm.add_cell(&[n[0].id(), n[1].id(), n[2].id()]).unwrap();
    /// # let body = Mesh::from_submesh(sm);
    /// # let fes = FiniteElementSpace::lagrange1(&body).unwrap();
    /// # let imposed = mesh::poi1_from_nodes(&n[..1]).unwrap();
    /// # let target = pyrucast::ops::model::heat_conduction(&fes, MaterialSymmetry::Isotropic).unwrap();
    /// let m = model::heat_conduction(&fes, MaterialSymmetry::Isotropic)?.union(
    ///     &model::dirichlet(&imposed, &target, "T",
    ///                       RelationSense::Equality)?)?;
    /// // The multipliers of **all** the model's constraints, shared.
    /// assert!(m.multiplier_mesh().node(0, 0, 0).is_ok());
    /// # Ok::<(), pyrucast::PyrucastError>(())
    /// ```
    pub fn multiplier_mesh(&self) -> Mesh {
        // The sub-models of a model share one `Coords`, so their zones go
        // together.
        Mesh::from_zones(
            self.into_iter()
                .flat_map(|h| h.read().multiplier_mesh().items().to_vec())
                .collect(),
        )
    }

    /// The dual (residual) variable conjugate to a primal `variable`, searched
    /// across all sub-models (first match), or `None` if no sub-model declares
    /// it — the row a constraint on `variable` sends its reaction to, which is
    /// how every constraint reads it from its target.
    ///
    /// ```
    /// # use pyrucast::ops::element_field::StrainMeasure;
    /// # use pyrucast::aggregate::Aggregate;
    /// # use pyrucast::atoms::{ElementType, Node};
    /// # use pyrucast::containers::finite_element_space::FiniteElementSpace;
    /// # use pyrucast::containers::mesh::{Mesh, SubMesh};
    /// # use pyrucast::containers::model::{Model, SubModel};
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # use pyrucast::models::tensor::Kinematics;
    /// # use pyrucast::models::symmetry::MaterialSymmetry;
    /// # use pyrucast::models::{Physics, RelationSense};
    /// # use pyrucast::ops::mesh;
    /// # use pyrucast::ops::model;
    /// # let coords = Handle::new(Coords::new(2).unwrap());
    /// # let n: Vec<Node> = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]
    /// #     .iter().map(|p| Node::create_in(coords.clone(), p).unwrap()).collect();
    /// # let mut sm = SubMesh::new(coords.clone(), ElementType::TRI3);
    /// # sm.add_cell(&[n[0].id(), n[1].id(), n[2].id()]).unwrap();
    /// # let body = Mesh::from_submesh(sm);
    /// # let fes = FiniteElementSpace::lagrange1(&body).unwrap();
    /// # let target = pyrucast::ops::model::heat_conduction(&fes, MaterialSymmetry::Isotropic).unwrap();
    /// # let zone = fes.get(0).unwrap();
    /// # let imposed = mesh::poi1_from_nodes(&n[..1]).unwrap();
    /// let m = model::elasticity(&fes, Kinematics::PlaneStress, MaterialSymmetry::Isotropic, StrainMeasure::Linear)?;
    /// // The conjugate dual, looked up across all the sub-models.
    /// assert_eq!(m.dual_of("u_y"), Some("f_y".into()));
    /// assert_eq!(m.dual_of("T"), None);
    /// # Ok::<(), pyrucast::PyrucastError>(())
    /// ```
    pub fn dual_of(&self, variable: &str) -> Option<String> {
        for h in self {
            if let Some(dual) = h.read().dual_of(variable) {
                return Some(dual);
            }
        }
        None
    }

    /// Build the constraint load (right-hand side) from `(constrained_node, g)`
    /// pairs — the model-level entry point of the helper. The
    /// model must hold **exactly one** constraint sub-model (as returned by
    /// `model::dirichlet` / `model::mpc`); it delegates to
    /// [`SubModel::constraint_rhs`], whose doc describes the node keying and the
    /// returned field.
    ///
    /// ```
    /// # use pyrucast::aggregate::Aggregate;
    /// # use pyrucast::atoms::{ElementType, Node};
    /// # use pyrucast::containers::finite_element_space::FiniteElementSpace;
    /// # use pyrucast::containers::mesh::{Mesh, SubMesh};
    /// # use pyrucast::containers::model::{Model, SubModel};
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # use pyrucast::models::tensor::Kinematics;
    /// # use pyrucast::models::symmetry::MaterialSymmetry;
    /// # use pyrucast::models::{Physics, RelationSense};
    /// # use pyrucast::ops::mesh;
    /// # let coords = Handle::new(Coords::new(2).unwrap());
    /// # let n: Vec<Node> = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]
    /// #     .iter().map(|p| Node::create_in(coords.clone(), p).unwrap()).collect();
    /// # let mut sm = SubMesh::new(coords.clone(), ElementType::TRI3);
    /// # sm.add_cell(&[n[0].id(), n[1].id(), n[2].id()]).unwrap();
    /// # let body = Mesh::from_submesh(sm);
    /// # let fes = FiniteElementSpace::lagrange1(&body).unwrap();
    /// # let imposed = mesh::poi1_from_nodes(&n[..1]).unwrap();
    /// # use pyrucast::containers::field::SubField;
    /// # use pyrucast::ops::model;
    /// # let target = pyrucast::ops::model::heat_conduction(&fes, MaterialSymmetry::Isotropic).unwrap();
    /// let m = model::heat_conduction(&fes, MaterialSymmetry::Isotropic)?.union(
    ///     &model::dirichlet(&imposed, &target, "T",
    ///                       RelationSense::Equality)?)?;
    /// // The whole model's constraint load, to be unioned into the load.
    /// let rhs = m.constraint_rhs(&[(n[0].id(), 100.0)])?;
    /// assert_eq!(rhs.get(0)?.read().components(), &["imposed".to_string()]);
    /// # Ok::<(), pyrucast::PyrucastError>(())
    /// ```
    pub fn constraint_rhs(&self, imposed: &[(NodeId, f64)]) -> Result<NodeField> {
        self.sole_constraint()?.read().constraint_rhs(imposed)
    }

    /// Build the constraint load from `(relation_index, g)` pairs — the
    /// model-level entry point that delegates to
    /// [`SubModel::constraint_rhs_by_index`] (relation keyed by its index rather
    /// than a node). The model must hold **exactly one** constraint sub-model.
    ///
    /// ```
    /// # use pyrucast::aggregate::Aggregate;
    /// # use pyrucast::atoms::{ElementType, Node};
    /// # use pyrucast::containers::finite_element_space::FiniteElementSpace;
    /// # use pyrucast::containers::mesh::{Mesh, SubMesh};
    /// # use pyrucast::containers::model::{Model, SubModel};
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # use pyrucast::models::tensor::Kinematics;
    /// # use pyrucast::models::symmetry::MaterialSymmetry;
    /// # use pyrucast::models::{Physics, RelationSense};
    /// # use pyrucast::ops::mesh;
    /// # use pyrucast::ops::model;
    /// # let coords = Handle::new(Coords::new(2).unwrap());
    /// # let n: Vec<Node> = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]
    /// #     .iter().map(|p| Node::create_in(coords.clone(), p).unwrap()).collect();
    /// # let mut sm = SubMesh::new(coords.clone(), ElementType::TRI3);
    /// # sm.add_cell(&[n[0].id(), n[1].id(), n[2].id()]).unwrap();
    /// # let body = Mesh::from_submesh(sm);
    /// # let fes = FiniteElementSpace::lagrange1(&body).unwrap();
    /// # let imposed = mesh::poi1_from_nodes(&n[..1]).unwrap();
    /// # let target = pyrucast::ops::model::heat_conduction(&fes, MaterialSymmetry::Isotropic).unwrap();
    /// let m = model::dirichlet(&imposed, &target, "T",
    ///                          RelationSense::Equality)?;
    /// // The indices run over the relations, constraint by constraint.
    /// assert!(m.constraint_rhs_by_index(&[(0, 100.0)]).is_ok());
    /// # Ok::<(), pyrucast::PyrucastError>(())
    /// ```
    pub fn constraint_rhs_by_index(&self, imposed: &[(usize, f64)]) -> Result<NodeField> {
        self.sole_constraint()?
            .read()
            .constraint_rhs_by_index(imposed)
    }

    /// The model's single constraint sub-model, or an error when it holds none
    /// or several. Shared lookup of the `constraint_rhs*` model-level helpers.
    fn sole_constraint(&self) -> Result<Handle<SubModel>> {
        let mut found: Option<Handle<SubModel>> = None;
        for h in self {
            if h.read().as_kind().relations().is_some() {
                if found.is_some() {
                    return Err(PyrucastError::Message(
                        "constraint_rhs: model holds several constraint sub-models; call it \
                         on a single-constraint model (e.g. the `dirichlet` / `mpc` object)"
                            .into(),
                    ));
                }
                found = Some(h.clone());
            }
        }
        found.ok_or_else(|| {
            PyrucastError::Message("constraint_rhs: model holds no constraint sub-model".into())
        })
    }

    /// Primal variable names — union over all sub-models, first-seen order.
    /// These are the **column labels** of the assembled matrices and the
    /// component names of the solution `SubNodeField`.
    ///
    /// ```
    /// # use pyrucast::ops::element_field::StrainMeasure;
    /// # use pyrucast::aggregate::Aggregate;
    /// # use pyrucast::atoms::{ElementType, Node};
    /// # use pyrucast::containers::finite_element_space::FiniteElementSpace;
    /// # use pyrucast::containers::mesh::{Mesh, SubMesh};
    /// # use pyrucast::containers::model::{Model, SubModel};
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # use pyrucast::models::tensor::Kinematics;
    /// # use pyrucast::models::symmetry::MaterialSymmetry;
    /// # use pyrucast::models::{Physics, RelationSense};
    /// # use pyrucast::ops::mesh;
    /// # use pyrucast::ops::model;
    /// # let coords = Handle::new(Coords::new(2).unwrap());
    /// # let n: Vec<Node> = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]
    /// #     .iter().map(|p| Node::create_in(coords.clone(), p).unwrap()).collect();
    /// # let mut sm = SubMesh::new(coords.clone(), ElementType::TRI3);
    /// # sm.add_cell(&[n[0].id(), n[1].id(), n[2].id()]).unwrap();
    /// # let body = Mesh::from_submesh(sm);
    /// # let fes = FiniteElementSpace::lagrange1(&body).unwrap();
    /// # let target = pyrucast::ops::model::heat_conduction(&fes, MaterialSymmetry::Isotropic).unwrap();
    /// # let zone = fes.get(0).unwrap();
    /// # let imposed = mesh::poi1_from_nodes(&n[..1]).unwrap();
    /// // The union of every sub-model's primals, deduplicated.
    /// let m = model::heat_conduction(&fes, MaterialSymmetry::Isotropic)?
    ///     .union(&model::elasticity(&fes, Kinematics::PlaneStress, MaterialSymmetry::Isotropic, StrainMeasure::Linear)?)?;
    /// assert_eq!(m.primal_vars(),
    ///            vec!["T".to_string(), "u_x".to_string(), "u_y".to_string()]);
    /// # Ok::<(), pyrucast::PyrucastError>(())
    /// ```
    pub fn primal_vars(&self) -> Vec<String> {
        let mut all: Vec<String> = Vec::new();
        for h in self {
            all.extend(h.read().primal_vars());
        }
        union_names(all)
    }

    /// Dual variable names — union over all sub-models, first-seen order.
    /// These are the **row labels** of the assembled matrices and the
    /// component names of the load `SubNodeField`.
    ///
    /// ```
    /// # use pyrucast::ops::element_field::StrainMeasure;
    /// # use pyrucast::aggregate::Aggregate;
    /// # use pyrucast::atoms::{ElementType, Node};
    /// # use pyrucast::containers::finite_element_space::FiniteElementSpace;
    /// # use pyrucast::containers::mesh::{Mesh, SubMesh};
    /// # use pyrucast::containers::model::{Model, SubModel};
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # use pyrucast::models::tensor::Kinematics;
    /// # use pyrucast::models::symmetry::MaterialSymmetry;
    /// # use pyrucast::models::{Physics, RelationSense};
    /// # use pyrucast::ops::mesh;
    /// # use pyrucast::ops::model;
    /// # let coords = Handle::new(Coords::new(2).unwrap());
    /// # let n: Vec<Node> = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]
    /// #     .iter().map(|p| Node::create_in(coords.clone(), p).unwrap()).collect();
    /// # let mut sm = SubMesh::new(coords.clone(), ElementType::TRI3);
    /// # sm.add_cell(&[n[0].id(), n[1].id(), n[2].id()]).unwrap();
    /// # let body = Mesh::from_submesh(sm);
    /// # let fes = FiniteElementSpace::lagrange1(&body).unwrap();
    /// # let target = pyrucast::ops::model::heat_conduction(&fes, MaterialSymmetry::Isotropic).unwrap();
    /// # let zone = fes.get(0).unwrap();
    /// # let imposed = mesh::poi1_from_nodes(&n[..1]).unwrap();
    /// let m = model::heat_conduction(&fes, MaterialSymmetry::Isotropic)?
    ///     .union(&model::elasticity(&fes, Kinematics::PlaneStress, MaterialSymmetry::Isotropic, StrainMeasure::Linear)?)?;
    /// assert_eq!(m.dual_vars(),
    ///            vec!["q".to_string(), "f_x".to_string(), "f_y".to_string()]);
    /// # Ok::<(), pyrucast::PyrucastError>(())
    /// ```
    pub fn dual_vars(&self) -> Vec<String> {
        let mut all: Vec<String> = Vec::new();
        for h in self {
            all.extend(h.read().dual_vars());
        }
        union_names(all)
    }

    /// Rebuild the [`FiniteElementSpace`] this model integrates on: the
    /// subspace of each sub-model with a law (the others — constraints, loads,
    /// exchanges — are skipped), in order — **one subspace per such sub-model**, a
    /// 1-to-1 correspondence (no deduplication). Subspace handles are **shared**,
    /// not copied. This is the exact inverse of the per-subspace operators of
    /// [`crate::ops::model`] (`model::elasticity(fes, MaterialSymmetry::Isotropic, StrainMeasure::Linear)` and friends build one
    /// sub-model per subspace).
    /// Errors if the model has no sub-model with a law (nothing to integrate on).
    /// Combined with [`FiniteElementSpace::mesh`], lets a caller recover the FE
    /// space (and mesh) from the model alone; a single sub-model's own subspace
    /// is [`SubModel::fespace`].
    ///
    /// ```
    /// # use pyrucast::aggregate::Aggregate;
    /// # use pyrucast::atoms::{ElementType, Node};
    /// # use pyrucast::containers::finite_element_space::FiniteElementSpace;
    /// # use pyrucast::containers::mesh::{Mesh, SubMesh};
    /// # use pyrucast::containers::model::{Model, SubModel};
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # use pyrucast::models::tensor::Kinematics;
    /// # use pyrucast::models::symmetry::MaterialSymmetry;
    /// # use pyrucast::models::{Physics, RelationSense};
    /// # use pyrucast::ops::mesh;
    /// # use pyrucast::ops::model;
    /// # let coords = Handle::new(Coords::new(2).unwrap());
    /// # let n: Vec<Node> = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]
    /// #     .iter().map(|p| Node::create_in(coords.clone(), p).unwrap()).collect();
    /// # let mut sm = SubMesh::new(coords.clone(), ElementType::TRI3);
    /// # sm.add_cell(&[n[0].id(), n[1].id(), n[2].id()]).unwrap();
    /// # let body = Mesh::from_submesh(sm);
    /// # let fes = FiniteElementSpace::lagrange1(&body).unwrap();
    /// # let target = pyrucast::ops::model::heat_conduction(&fes, MaterialSymmetry::Isotropic).unwrap();
    /// # let zone = fes.get(0).unwrap();
    /// # let imposed = mesh::poi1_from_nodes(&n[..1]).unwrap();
    /// // The FE space is **deduced** from the model: that is what lets the
    /// // assembly operators receive nothing but the model.
    /// let m = model::heat_conduction(&fes, MaterialSymmetry::Isotropic)?;
    /// assert_eq!(m.fespace()?.len(), fes.len());
    /// # Ok::<(), pyrucast::PyrucastError>(())
    /// ```
    pub fn fespace(&self) -> Result<FiniteElementSpace> {
        let mut fes = FiniteElementSpace::empty();
        for h in self {
            let sub = h.read();
            if sub.has_behavior()
                && let Some(fespace) = sub.fespace()
            {
                fes.add_sub(fespace.clone())?;
            }
        }
        if fes.is_empty() {
            return Err(PyrucastError::Message(
                "Model::fespace: model has no domain sub-model to integrate on".into(),
            ));
        }
        Ok(fes)
    }

    /// A fresh [`Model`] holding only the sub-models **whose nature set contains**
    /// the given [`Physics`] (`model.filter(Physics::Mechanical)` → every
    /// sub-model that is at least mechanical, including a coupled one).
    ///
    /// Sub-model order is preserved and the handles are **shared** (no deep
    /// copy); the result may be empty. The matrix-side counterpart is
    /// [`Matrix::filter`](crate::containers::matrix::Matrix::filter).
    ///
    /// ```
    /// # use pyrucast::ops::element_field::StrainMeasure;
    /// # use pyrucast::aggregate::Aggregate;
    /// # use pyrucast::atoms::{ElementType, Node};
    /// # use pyrucast::containers::finite_element_space::FiniteElementSpace;
    /// # use pyrucast::containers::mesh::{Mesh, SubMesh};
    /// # use pyrucast::containers::model::{Model, SubModel};
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # use pyrucast::models::tensor::Kinematics;
    /// # use pyrucast::models::symmetry::MaterialSymmetry;
    /// # use pyrucast::models::{Physics, RelationSense};
    /// # use pyrucast::ops::mesh;
    /// # use pyrucast::ops::model;
    /// # let coords = Handle::new(Coords::new(2).unwrap());
    /// # let n: Vec<Node> = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]
    /// #     .iter().map(|p| Node::create_in(coords.clone(), p).unwrap()).collect();
    /// # let mut sm = SubMesh::new(coords.clone(), ElementType::TRI3);
    /// # sm.add_cell(&[n[0].id(), n[1].id(), n[2].id()]).unwrap();
    /// # let body = Mesh::from_submesh(sm);
    /// # let fes = FiniteElementSpace::lagrange1(&body).unwrap();
    /// # let target = pyrucast::ops::model::heat_conduction(&fes, MaterialSymmetry::Isotropic).unwrap();
    /// # let zone = fes.get(0).unwrap();
    /// # let imposed = mesh::poi1_from_nodes(&n[..1]).unwrap();
    /// let m = model::heat_conduction(&fes, MaterialSymmetry::Isotropic)?
    ///     .union(&model::elasticity(&fes, Kinematics::PlaneStress, MaterialSymmetry::Isotropic, StrainMeasure::Linear)?)?;
    /// // Extracting one physics from the multi-physics model — the sub-models
    /// // are **shared**, not copied.
    /// assert_eq!(m.filter(Physics::Thermal).primal_vars(), vec!["T".to_string()]);
    /// assert!(m.filter(Physics::Diffusion).is_empty());
    /// # Ok::<(), pyrucast::PyrucastError>(())
    /// ```
    pub fn filter(&self, physics: Physics) -> Model {
        self.keep(|natures| natures.contains(&physics))
    }

    /// The complement of [`filter`](Self::filter): a fresh [`Model`] holding only
    /// the sub-models **whose nature set does not contain** the given
    /// [`Physics`].
    ///
    /// The two compose, one condition each: a constraint carries the nature of
    /// the physics it pins as well as [`Physics::Constraint`], so
    /// `filter(Mechanical)` is the mechanics **with** its supports and
    /// `filter(Mechanical).exclude(Constraint)` the mechanics alone. Order is
    /// preserved and handles are shared, as for `filter`.
    ///
    /// ```
    /// # use pyrucast::models::symmetry::MaterialSymmetry;
    /// # use pyrucast::ops::element_field::StrainMeasure;
    /// # use pyrucast::aggregate::Aggregate;
    /// # use pyrucast::atoms::{ElementType, Node};
    /// # use pyrucast::containers::finite_element_space::FiniteElementSpace;
    /// # use pyrucast::containers::mesh::{Mesh, SubMesh};
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # use pyrucast::models::tensor::Kinematics;
    /// # use pyrucast::models::{Physics, RelationSense};
    /// # use pyrucast::ops::{mesh, model};
    /// # let coords = Handle::new(Coords::new(2).unwrap());
    /// # let n: Vec<Node> = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]
    /// #     .iter().map(|p| Node::create_in(coords.clone(), p).unwrap()).collect();
    /// # let mut sm = SubMesh::new(coords.clone(), ElementType::TRI3);
    /// # sm.add_cell(&[n[0].id(), n[1].id(), n[2].id()]).unwrap();
    /// # let fes = FiniteElementSpace::lagrange1(&Mesh::from_submesh(sm)).unwrap();
    /// # let support = mesh::poi1_from_nodes(&n[..1]).unwrap();
    /// let solid = model::elasticity(&fes, Kinematics::PlaneStress, MaterialSymmetry::Isotropic, StrainMeasure::Linear)?;
    /// let clamped = solid.union(&model::dirichlet(&support, &solid, "u_x", RelationSense::Equality)?)?;
    /// // The support is mechanical too: it comes with the mechanics…
    /// assert_eq!(clamped.filter(Physics::Mechanical).len(), 2);
    /// // …and leaves it when constraints are excluded.
    /// let solid_only = clamped.filter(Physics::Mechanical).exclude(Physics::Constraint);
    /// assert_eq!(solid_only.primal_vars(), vec!["u_x".to_string(), "u_y".to_string()]);
    /// # Ok::<(), pyrucast::PyrucastError>(())
    /// ```
    pub fn exclude(&self, physics: Physics) -> Model {
        self.keep(|natures| !natures.contains(&physics))
    }

    /// The model with each contact sub-model replaced by `update(contact)`,
    /// every other sub-model shared — order kept. The core of
    /// [`update_contact`](crate::ops::model::update_contact()).
    pub(crate) fn map_contacts(
        &self,
        update: impl Fn(&crate::models::contact::Contact) -> crate::models::contact::Contact,
    ) -> Model {
        let mut out = Model::empty();
        for h in self {
            let updated = match &*h.read() {
                SubModel::Contact(c) => Some(Handle::new(SubModel::Contact(update(c)))),
                _ => None,
            };
            out.push(updated.unwrap_or_else(|| h.clone()));
        }
        out.post_push();
        out
    }

    /// The sub-models whose nature set passes `keep`, handles shared.
    fn keep(&self, keep: impl Fn(&[Physics]) -> bool) -> Model {
        // Built sub-model by sub-model rather than through `subset`: that one is
        // fallible on an out-of-range index, which selecting by predicate cannot
        // produce. The kept sub-models come from one model, hence one `Coords`:
        // `check_push` has nothing to refuse, and a plain `push` never fails.
        // Nothing matching yields an empty model.
        let mut out = Model::empty();
        for h in self {
            if keep(h.read().physics()) {
                out.push(h.clone());
            }
        }
        out.post_push();
        out
    }
}

// ─── Helpers ───────────────────────────────────────────────────────────────

fn union_names<I: IntoIterator<Item = String>>(iter: I) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    for name in iter {
        if !out.contains(&name) {
            out.push(name);
        }
    }
    out
}

// ─── Unit tests ────────────────────────────────────────────────────────────

// ─── Archive ────────────────────────────────────────────────────────────────

impl crate::archive::Archivable for SubModel {
    const TAG: &'static str = "SubModel";
}

impl crate::archive::Archivable for Model {
    const TAG: &'static str = "Model";
}

#[cfg(test)]
mod tests {

    /// A one-cell conduction model on `coords`, to be the target a constraint
    /// names. A Dirichlet reads its dual and checks its variable there.
    #[cfg(test)]
    fn target_conduction(coords: &Handle<Coords>, a: &Node) -> Model {
        let b = Node::create_in(coords.clone(), &[1.0]).unwrap();
        let mut sm = SubMesh::new(coords.clone(), crate::atoms::ElementType::SEG2);
        sm.add_cell(&[a.id(), b.id()]).unwrap();
        let fes = crate::containers::finite_element_space::FiniteElementSpace::lagrange1(
            &Mesh::from_submesh(sm),
        )
        .unwrap();
        crate::ops::model::heat_conduction(&fes, MaterialSymmetry::Isotropic).unwrap()
    }
    use super::*;
    use crate::aggregate::Aggregate;
    use crate::atoms::ElementType;
    use crate::atoms::Node;
    use crate::containers::element_field::ElementField;
    use crate::containers::field::SubField;
    use crate::containers::finite_element_space::FiniteElementSpace;
    use crate::containers::mesh::Mesh;
    use crate::containers::mesh::SubMesh;
    use crate::coords::Coords;
    use crate::handle::Handle;
    use crate::models::{owned_components, IMPOSED};
    use crate::ops::model;

    /// Returns `(coords, a_id, b_id, model, materials)`.
    fn build_seg2_heat_model(
        length: f64,
        k: f64,
        dirichlet_at_left: bool,
    ) -> (Handle<Coords>, NodeId, NodeId, Model, ElementField) {
        let coords = Handle::new(Coords::new(1).unwrap());
        let a = Node::create_in(coords.clone(), &[0.0]).unwrap();
        let b = Node::create_in(coords.clone(), &[length]).unwrap();
        let mut mesh = Mesh::from_submesh(SubMesh::new(coords.clone(), ElementType::SEG2));
        mesh.add_cell(&[a.id(), b.id()]).unwrap();
        let fes = FiniteElementSpace::lagrange1(&mesh).unwrap();
        let sub = fes.get(0).unwrap();

        let mut mat = SubElementField::new(sub.clone(), vec!["k".into()]).unwrap();
        mat.set_uniform("k", k).unwrap();
        let mut materials = ElementField::empty();
        materials.add_sub(Handle::new(mat)).unwrap();

        let mut model = Model::empty();
        model
            .add_sub(Handle::new(
                SubModel::heat_conduction(sub, MaterialSymmetry::Isotropic).unwrap(),
            ))
            .unwrap();
        if dirichlet_at_left {
            let imposed =
                Mesh::from_submesh(SubMesh::poi1_from_nodes(std::slice::from_ref(&a)).unwrap());
            model
                .add_sub(Handle::new(
                    SubModel::dirichlet(&imposed, &model, "T", Default::default()).unwrap(),
                ))
                .unwrap();
        }
        (coords, a.id(), b.id(), model, materials)
    }

    #[test]
    fn primal_dual_vars_for_heat_conduction_alone() {
        let (_cfg, _, _, model, _mat) = build_seg2_heat_model(1.0, 1.0, false);
        assert_eq!(model.primal_vars(), vec!["T".to_string()]);
        assert_eq!(model.dual_vars(), vec!["q".to_string()]);
    }

    #[test]
    fn primal_dual_vars_include_lagrange_after_dirichlet() {
        let (_cfg, _, _, model, _mat) = build_seg2_heat_model(1.0, 1.0, true);
        assert_eq!(
            model.primal_vars(),
            vec!["T".to_string(), "lambda".to_string()]
        );
        // Dual side: "q" from heat conduction + "imposed" (the Dirichlet
        // dual — a name distinct from the primal "T").
        assert_eq!(
            model.dual_vars(),
            vec!["q".to_string(), "imposed".to_string()]
        );
    }

    #[test]
    fn physics_nature_per_submodel() {
        // Heat conduction (Thermal) + a Dirichlet on T: a constraint, and a
        // thermal one, the nature of what it pins.
        let (_cfg, _, _, model, _mat) = build_seg2_heat_model(1.0, 1.0, true);
        let natures: Vec<Vec<Physics>> =
            model.iter().map(|h| h.read().physics().to_vec()).collect();
        assert_eq!(
            natures,
            vec![
                vec![Physics::Thermal],
                vec![Physics::Constraint, Physics::Thermal]
            ]
        );
    }

    #[test]
    fn filter_selects_submodels_by_physics() {
        let (_cfg, _, _, model, _mat) = build_seg2_heat_model(1.0, 1.0, true);
        assert_eq!(model.len(), 2);

        // The thermal physics comes with the Dirichlet that pins it…
        let thermal = model.filter(Physics::Thermal);
        assert_eq!(thermal.len(), 2);
        // …and leaves it when constraints are excluded.
        let conduction = thermal.exclude(Physics::Constraint);
        assert_eq!(conduction.len(), 1);
        assert_eq!(
            conduction.get(0).unwrap().read().physics(),
            &[Physics::Thermal]
        );

        let constraint = model.filter(Physics::Constraint);
        assert_eq!(constraint.len(), 1);
        assert_eq!(
            constraint.get(0).unwrap().read().physics(),
            &[Physics::Constraint, Physics::Thermal]
        );

        // A nature no sub-model has yields an empty model; excluding one keeps all.
        assert_eq!(model.filter(Physics::Mechanical).len(), 0);
        assert_eq!(model.exclude(Physics::Mechanical).len(), 2);
    }

    #[test]
    fn assembled_blocks_carry_physics_and_matrix_filters() {
        // Heat conduction (one computed block) + Dirichlet (a literal C/Cᵀ pair).
        let (_cfg, _, _, model, materials) = build_seg2_heat_model(1.0, 1.0, true);
        let k = crate::ops::matrix::stiffness(&model, &materials).unwrap();

        // Every assembled block is tagged (non-empty), computed and literal alike.
        for h in &k {
            assert!(!h.read().physics().is_empty(), "assembled block is tagged");
        }
        // The matrix as a whole reports both natures present.
        let present = k.physics();
        assert!(present.contains(&Physics::Thermal));
        assert!(present.contains(&Physics::Constraint));

        // The constraint filter keeps only the Dirichlet C/Cᵀ pair.
        let constraint = k.filter(Physics::Constraint);
        assert_eq!(constraint.len(), 2);
        for h in &constraint {
            assert_eq!(h.read().physics(), &[Physics::Constraint, Physics::Thermal]);
        }

        // The thermal filter keeps the heat-conduction block and the pair that
        // pins it; excluding the constraint leaves the conduction block alone.
        let thermal = k.filter(Physics::Thermal);
        assert_eq!(thermal.len(), 3);
        assert_eq!(thermal.exclude(Physics::Constraint).len(), 1);
    }

    /// Heat conduction on `[0, L]` with one SEG2 of length L and k = 1:
    /// `K_local = (k/L) [[1, -1], [-1, 1]]` (analytical, see Hughes 1.4).
    #[test]
    fn heat_conduction_assembles_analytical_seg2_stiffness() {
        let length = 2.0;
        let k_val = 1.5;
        let (_cfg, a_id, b_id, model, materials) = build_seg2_heat_model(length, k_val, false);
        let k = crate::ops::matrix::stiffness(&model, &materials).unwrap();

        assert_eq!(k.n_rows().unwrap(), 2);
        assert_eq!(k.n_cols().unwrap(), 2);
        let expected = k_val / length;
        let tol = 1e-12;
        assert!((k.get(a_id, "q", a_id, "T").unwrap() - expected).abs() < tol);
        assert!((k.get(a_id, "q", b_id, "T").unwrap() + expected).abs() < tol);
        assert!((k.get(b_id, "q", a_id, "T").unwrap() + expected).abs() < tol);
        assert!((k.get(b_id, "q", b_id, "T").unwrap() - expected).abs() < tol);
    }

    /// Two SEG2 elements sharing the middle node form the classic
    /// tridiagonal `(1, -2, 1)` pattern after assembly.
    #[test]
    fn two_seg2_assembly_is_tridiagonal() {
        let coords = Handle::new(Coords::new(1).unwrap());
        let n0 = Node::create_in(coords.clone(), &[0.0]).unwrap();
        let n1 = Node::create_in(coords.clone(), &[1.0]).unwrap();
        let n2 = Node::create_in(coords.clone(), &[2.0]).unwrap();
        let mut mesh = Mesh::from_submesh(SubMesh::new(coords.clone(), ElementType::SEG2));
        mesh.add_cell(&[n0.id(), n1.id()]).unwrap();
        mesh.add_cell(&[n1.id(), n2.id()]).unwrap();
        let fes = FiniteElementSpace::lagrange1(&mesh).unwrap();
        let sub = fes.get(0).unwrap();
        let mut mat = SubElementField::new(sub.clone(), vec!["k".into()]).unwrap();
        mat.set_uniform("k", 1.0).unwrap();
        let mut materials = ElementField::empty();
        materials.add_sub(Handle::new(mat)).unwrap();

        let mut model = Model::empty();
        model
            .add_sub(Handle::new(
                SubModel::heat_conduction(sub, MaterialSymmetry::Isotropic).unwrap(),
            ))
            .unwrap();
        let k = crate::ops::matrix::stiffness(&model, &materials).unwrap();
        assert_eq!(k.n_rows().unwrap(), 3);
        assert_eq!(k.n_cols().unwrap(), 3);

        let v = |i: NodeId, j: NodeId| k.get(i, "q", j, "T").unwrap();
        let tol = 1e-12;
        // h = 1 ⇒ K_global = [[1, -1, 0], [-1, 2, -1], [0, -1, 1]].
        assert!((v(n0.id(), n0.id()) - 1.0).abs() < tol);
        assert!((v(n0.id(), n1.id()) + 1.0).abs() < tol);
        assert!((v(n0.id(), n2.id())).abs() < tol);
        assert!((v(n1.id(), n0.id()) + 1.0).abs() < tol);
        assert!((v(n1.id(), n1.id()) - 2.0).abs() < tol);
        assert!((v(n1.id(), n2.id()) + 1.0).abs() < tol);
        assert!((v(n2.id(), n0.id())).abs() < tol);
        assert!((v(n2.id(), n1.id()) + 1.0).abs() < tol);
        assert!((v(n2.id(), n2.id()) - 1.0).abs() < tol);
    }

    /// Dirichlet on the left node creates a multiplier node and writes
    /// both `C` and `Cᵀ` entries (each value 1.0).
    #[test]
    fn dirichlet_adds_one_multiplier_node_and_two_block_entries() {
        let (coords, a_id, _b_id, model, materials) = build_seg2_heat_model(1.0, 1.0, true);

        // The Coords grew by one node (the multiplier).
        let n_nodes = coords.read().node_count();
        assert_eq!(n_nodes, 3);

        let k = crate::ops::matrix::stiffness(&model, &materials).unwrap();
        // 2 real "q" rows + 1 multiplier "T" row = 3 rows.
        // 2 real "T" cols + 1 multiplier "lambda" col = 3 cols.
        assert_eq!(k.n_rows().unwrap(), 3);
        assert_eq!(k.n_cols().unwrap(), 3);

        // Find the multiplier node id: the only NodeId that appears in
        // a row labelled "imposed" of K.
        let row_dofs = k.row_dofs().unwrap();
        let mult = row_dofs
            .iter()
            .find(|(_, name)| name == "imposed")
            .expect("multiplier row missing")
            .0;

        // C entry: (mult, "imposed") × (a_id, "T") = 1
        assert_eq!(k.get(mult, "imposed", a_id, "T").unwrap(), 1.0);
        // Cᵀ entry: (a_id, "q") × (mult, "lambda") = 1
        assert_eq!(k.get(a_id, "q", mult, "lambda").unwrap(), 1.0);
        // Ensure the multiplier appears as a column.
        let col_dofs = k.col_dofs().unwrap();
        let lambda_col_present = col_dofs
            .iter()
            .any(|(n, name)| name == "lambda" && *n == mult);
        assert!(lambda_col_present);
    }

    /// A constraint mints its multiplier nodes beside the constrained nodes;
    /// its multiplier submesh is their only holder, so dropping the sub-model
    /// releases them.
    #[test]
    fn multiplier_nodes_live_with_their_mesh() {
        let coords = Handle::new(Coords::new(1).unwrap());
        let a = Node::create_in(coords.clone(), &[0.0]).unwrap();

        let imposed =
            Mesh::from_submesh(SubMesh::poi1_from_nodes(std::slice::from_ref(&a)).unwrap());
        let target = target_conduction(&coords, &a);
        let sub = SubModel::dirichlet(&imposed, &target, "T", Default::default()).unwrap();
        // The multiplier node is minted by the sub-model, beside the imposed
        // node, and owned by its multiplier submesh alone.
        let mult_id = sub.multiplier_nodes()[0];
        assert_ne!(mult_id, a.id());
        assert_eq!(coords.read().refcount(mult_id), 1);

        // Drop the sub-model: the last holder of the multiplier submesh is
        // gone ⇒ the node is released.
        drop(sub);
        assert_eq!(coords.read().refcount(mult_id), 0);
    }

    #[test]
    fn dirichlet_empty_imposed_mesh_rejected() {
        let coords = Handle::new(Coords::new(1).unwrap());
        let a = Node::create_in(coords.clone(), &[0.0]).unwrap();
        let target = target_conduction(&coords, &a);
        let empty = Mesh::empty();
        assert!(SubModel::dirichlet(&empty, &target, "T", Default::default()).is_err());
    }

    #[test]
    fn heat_conduction_errors_on_missing_k_component() {
        // Material has only "rho_cp", not "k": stiffness assembly must fail.
        let coords = Handle::new(Coords::new(1).unwrap());
        let a = Node::create_in(coords.clone(), &[0.0]).unwrap();
        let b = Node::create_in(coords.clone(), &[1.0]).unwrap();
        let mut mesh = Mesh::from_submesh(SubMesh::new(coords, ElementType::SEG2));
        mesh.add_cell(&[a.id(), b.id()]).unwrap();
        let fes = FiniteElementSpace::lagrange1(&mesh).unwrap();
        let sub = fes.get(0).unwrap();
        let mat = SubElementField::new(sub.clone(), vec!["rho_cp".into()]).unwrap();
        let mut materials = ElementField::empty();
        materials.add_sub(Handle::new(mat)).unwrap();
        let mut model = Model::empty();
        model
            .add_sub(Handle::new(
                SubModel::heat_conduction(sub, MaterialSymmetry::Isotropic).unwrap(),
            ))
            .unwrap();
        assert!(crate::ops::matrix::stiffness(&model, &materials).is_err());
    }

    #[test]
    fn empty_model_has_no_vars_and_empty_mass() {
        let model = Model::empty();
        assert_eq!(model.primal_vars(), Vec::<String>::new());
        assert_eq!(model.dual_vars(), Vec::<String>::new());
        let m = crate::ops::matrix::mass(&model, &ElementField::empty()).unwrap();
        assert_eq!(m.n_rows().unwrap(), 0);
        assert_eq!(m.n_cols().unwrap(), 0);
    }

    /// Parent-level `model::heat_conduction(&fes, MaterialSymmetry::Isotropic)` builds one sub-model per
    /// subspace and matches the hand-rolled `SubModel` + `add_sub` path, and
    /// `union` composes it with a Dirichlet `Model`.
    #[test]
    fn parent_operators_span_subspaces_and_compose() {
        let coords = Handle::new(Coords::new(1).unwrap());
        let n0 = Node::create_in(coords.clone(), &[0.0]).unwrap();
        let n1 = Node::create_in(coords.clone(), &[1.0]).unwrap();
        let n2 = Node::create_in(coords.clone(), &[2.0]).unwrap();

        // Two SEG2 zones, one SubMesh each → fes with two subspaces.
        let mut mesh = Mesh::empty();
        let sm_a = {
            let mut sm = SubMesh::new(coords.clone(), ElementType::SEG2);
            sm.add_cell(&[n0.id(), n1.id()]).unwrap();
            Handle::new(sm)
        };
        let sm_b = {
            let mut sm = SubMesh::new(coords.clone(), ElementType::SEG2);
            sm.add_cell(&[n1.id(), n2.id()]).unwrap();
            Handle::new(sm)
        };
        mesh.add_sub(sm_a).unwrap();
        mesh.add_sub(sm_b).unwrap();
        let fes = FiniteElementSpace::lagrange1(&mesh).unwrap();

        // One conduction sub-model per subspace.
        let hc = model::heat_conduction(&fes, MaterialSymmetry::Isotropic).unwrap();
        assert_eq!(hc.len(), 2);
        assert_eq!(hc.primal_vars(), vec!["T".to_string()]);
        assert_eq!(hc.dual_vars(), vec!["q".to_string()]);

        // Compose with a Dirichlet model via `union` (Python `|`).
        let imp = Mesh::from_submesh(SubMesh::poi1_from_nodes(std::slice::from_ref(&n0)).unwrap());
        let dir = model::dirichlet(&imp, &hc, "T", Default::default()).unwrap();
        assert_eq!(dir.len(), 1);
        let full = hc.union(&dir).unwrap();
        assert_eq!(full.len(), 3);
        assert_eq!(
            full.primal_vars(),
            vec!["T".to_string(), "lambda".to_string()]
        );
    }

    /// Single-subspace `fes` → unit `Model` (the common case).
    #[test]
    fn parent_heat_conduction_unit_case() {
        let coords = Handle::new(Coords::new(1).unwrap());
        let a = Node::create_in(coords.clone(), &[0.0]).unwrap();
        let b = Node::create_in(coords.clone(), &[1.0]).unwrap();
        let mut mesh = Mesh::from_submesh(SubMesh::new(coords, ElementType::SEG2));
        mesh.add_cell(&[a.id(), b.id()]).unwrap();
        let fes = FiniteElementSpace::lagrange1(&mesh).unwrap();
        let model = model::heat_conduction(&fes, MaterialSymmetry::Isotropic).unwrap();
        assert_eq!(model.len(), 1);
    }

    #[test]
    fn debug_and_display() {
        let (_cfg, _, _, model, _mat) = build_seg2_heat_model(1.0, 1.0, true);
        let d = format!("{:?}", model);
        assert!(d.contains("Model"));
        let s = format!("{}", model);
        assert!(s.contains("Model"));
        assert!(s.contains("2 sub-model"));
    }

    /// Two SEG2 zones with **different** conductivities, each carried by
    /// its own sub-model and its own SubElementField in a shared
    /// ElementField. The assembler must pick the right material per
    /// SubFiniteElementSpace.
    #[test]
    fn assemble_picks_per_zone_material() {
        let coords = Handle::new(Coords::new(1).unwrap());
        let n0 = Node::create_in(coords.clone(), &[0.0]).unwrap();
        let n1 = Node::create_in(coords.clone(), &[1.0]).unwrap();
        let n2 = Node::create_in(coords.clone(), &[2.0]).unwrap();

        // Zone A: SEG2 on [0, 1]. Zone B: SEG2 on [1, 2]. Each as its own
        // SubMesh inside one Mesh.
        let mut mesh = Mesh::empty();
        let sm_a = {
            let mut sm = SubMesh::new(coords.clone(), ElementType::SEG2);
            sm.add_cell(&[n0.id(), n1.id()]).unwrap();
            Handle::new(sm)
        };
        let sm_b = {
            let mut sm = SubMesh::new(coords.clone(), ElementType::SEG2);
            sm.add_cell(&[n1.id(), n2.id()]).unwrap();
            Handle::new(sm)
        };
        mesh.add_sub(sm_a).unwrap();
        mesh.add_sub(sm_b).unwrap();

        let fes = FiniteElementSpace::lagrange1(&mesh).unwrap();
        let sub_a = fes.get(0).unwrap();
        let sub_b = fes.get(1).unwrap();

        // Different conductivities on each zone.
        let k_a = 1.0;
        let k_b = 4.0;
        let mut mat_a = SubElementField::new(sub_a.clone(), vec!["k".into()]).unwrap();
        mat_a.set_uniform("k", k_a).unwrap();
        let mut mat_b = SubElementField::new(sub_b.clone(), vec!["k".into()]).unwrap();
        mat_b.set_uniform("k", k_b).unwrap();
        let mut materials = ElementField::empty();
        materials.add_sub(Handle::new(mat_a)).unwrap();
        materials.add_sub(Handle::new(mat_b)).unwrap();

        let mut model = Model::empty();
        model
            .add_sub(Handle::new(
                SubModel::heat_conduction(sub_a, MaterialSymmetry::Isotropic).unwrap(),
            ))
            .unwrap();
        model
            .add_sub(Handle::new(
                SubModel::heat_conduction(sub_b, MaterialSymmetry::Isotropic).unwrap(),
            ))
            .unwrap();

        let k = crate::ops::matrix::stiffness(&model, &materials).unwrap();

        // For a SEG2 of length h = 1 and conductivity k:
        // K_local = (k / h) [[1, -1], [-1, 1]] = k [[1, -1], [-1, 1]].
        let tol = 1e-12;
        let v = |i: NodeId, j: NodeId| k.get(i, "q", j, "T").unwrap();
        // Diagonal at n0 = k_a only.
        assert!((v(n0.id(), n0.id()) - k_a).abs() < tol);
        // Diagonal at n1 = k_a + k_b (shared node).
        assert!((v(n1.id(), n1.id()) - (k_a + k_b)).abs() < tol);
        // Diagonal at n2 = k_b only.
        assert!((v(n2.id(), n2.id()) - k_b).abs() < tol);
        // Off-diagonals.
        assert!((v(n0.id(), n1.id()) + k_a).abs() < tol);
        assert!((v(n1.id(), n2.id()) + k_b).abs() < tol);
    }

    #[test]
    fn physics_declares_material_components() {
        let coords = Handle::new(Coords::new(1).unwrap());
        let a = Node::create_in(coords.clone(), &[0.0]).unwrap();
        let b = Node::create_in(coords.clone(), &[1.0]).unwrap();
        let mut mesh = Mesh::from_submesh(SubMesh::new(coords.clone(), ElementType::SEG2));
        mesh.add_cell(&[a.id(), b.id()]).unwrap();
        let fes = FiniteElementSpace::lagrange1(&mesh).unwrap();
        let sub = fes.get(0).unwrap();
        let hc = SubModel::heat_conduction(sub, MaterialSymmetry::Isotropic).unwrap();
        assert_eq!(hc.material_components(), Some(owned_components(&["k"])));

        let imposed =
            Mesh::from_submesh(SubMesh::poi1_from_nodes(std::slice::from_ref(&a)).unwrap());
        let target = target_conduction(&coords, &a);
        let dir = SubModel::dirichlet(&imposed, &target, "T", Default::default()).unwrap();
        assert!(dir.material_components().is_none());
    }

    /// `crate::ops::matrix::stiffness` must fail with a clear error when no
    /// SubElementField matches a conduction's FE subspace.
    #[test]
    fn assemble_errors_when_no_material_matches_fespace() {
        let coords = Handle::new(Coords::new(1).unwrap());
        let a = Node::create_in(coords.clone(), &[0.0]).unwrap();
        let b = Node::create_in(coords.clone(), &[1.0]).unwrap();
        let mut mesh = Mesh::from_submesh(SubMesh::new(coords, ElementType::SEG2));
        mesh.add_cell(&[a.id(), b.id()]).unwrap();
        let fes = FiniteElementSpace::lagrange1(&mesh).unwrap();
        let sub = fes.get(0).unwrap();

        // Empty ElementField — no SubElementField matches anything.
        let materials = ElementField::empty();
        let mut model = Model::empty();
        model
            .add_sub(Handle::new(
                SubModel::heat_conduction(sub, MaterialSymmetry::Isotropic).unwrap(),
            ))
            .unwrap();
        let err = crate::ops::matrix::stiffness(&model, &materials).unwrap_err();
        assert!(format!("{}", err).contains("no SubElementField"));
    }

    // ── constraint_rhs ──────────────────────────────────────────────────────

    /// Dirichlet: keying by the constrained node writes `g` at the multiplier
    /// node, on the constraint's dual component (`imposed`), and the field
    /// lives on the multiplier — not the constrained — node.
    #[test]
    fn constraint_rhs_dirichlet_writes_g_at_multiplier() {
        let coords = Handle::new(Coords::new(1).unwrap());
        let a = Node::create_in(coords.clone(), &[0.0]).unwrap();
        let imposed =
            Mesh::from_submesh(SubMesh::poi1_from_nodes(std::slice::from_ref(&a)).unwrap());
        let target = target_conduction(&coords, &a);
        let dirichlet = model::dirichlet(&imposed, &target, "T", Default::default()).unwrap();

        let rhs = dirichlet.constraint_rhs(&[(a.id(), 3.0)]).unwrap();
        let mult_id = dirichlet.multiplier_mesh().node(0, 0, 0).unwrap().id();
        assert_eq!(rhs.value(mult_id, "imposed").unwrap(), 3.0);
        // Written on the multiplier node, not the constrained one.
        assert!(rhs.value(a.id(), "imposed").is_err());
    }

    /// MPC: a relation is keyed by *any* of its term nodes, both resolving to
    /// the same multiplier node and value. Non-cited relations default to 0.
    #[test]
    fn constraint_rhs_mpc_keyed_by_any_term_node() {
        let coords = Handle::new(Coords::new(1).unwrap());
        let a = Node::create_in(coords.clone(), &[0.0]).unwrap();
        let b = Node::create_in(coords, &[1.0]).unwrap();
        let mesh_a =
            Mesh::from_submesh(SubMesh::poi1_from_nodes(std::slice::from_ref(&a)).unwrap());
        let mesh_b =
            Mesh::from_submesh(SubMesh::poi1_from_nodes(std::slice::from_ref(&b)).unwrap());
        let target = target_conduction(&a.coords(), &a);
        let model = model::mpc(
            &[(&mesh_b, "T", 1.0), (&mesh_a, "T", -1.0)],
            &target,
            Default::default(),
        )
        .unwrap();
        let mult_id = model.multiplier_mesh().node(0, 0, 0).unwrap().id();

        let rhs = model.constraint_rhs(&[(b.id(), 2.5)]).unwrap();
        assert_eq!(rhs.value(mult_id, IMPOSED).unwrap(), 2.5);
        // The other term node keys the same relation → same field.
        let rhs2 = model.constraint_rhs(&[(a.id(), 2.5)]).unwrap();
        assert_eq!(rhs2.value(mult_id, IMPOSED).unwrap(), 2.5);
    }

    /// A model without any constraint sub-model rejects the call.
    #[test]
    fn constraint_rhs_errors_without_constraint() {
        let (_c, _a, _b, model, _m) = build_seg2_heat_model(1.0, 1.0, false);
        assert!(model.constraint_rhs(&[]).is_err());
    }

    /// A node keying two *distinct* relations (here node `a`, a term of both) is
    /// ambiguous and rejected; a node keying a single relation still resolves.
    #[test]
    fn constraint_rhs_rejects_node_keying_several_relations() {
        let coords = Handle::new(Coords::new(1).unwrap());
        let a = Node::create_in(coords.clone(), &[0.0]).unwrap();
        let b = Node::create_in(coords.clone(), &[1.0]).unwrap();
        let c = Node::create_in(coords.clone(), &[2.0]).unwrap();

        // Term 1 uses `a` in *both* relations; term 2 uses `b` then `c`.
        let mut t1 = SubMesh::new(coords.clone(), ElementType::POI1);
        t1.add_cell(&[a.id()]).unwrap();
        t1.add_cell(&[a.id()]).unwrap();
        let t1_mesh = Mesh::from_submesh(t1);
        let mut t2 = SubMesh::new(coords, ElementType::POI1);
        t2.add_cell(&[b.id()]).unwrap();
        t2.add_cell(&[c.id()]).unwrap();
        let t2_mesh = Mesh::from_submesh(t2);

        let target = target_conduction(&a.coords(), &a);
        let model = model::mpc(
            &[(&t1_mesh, "T", 1.0), (&t2_mesh, "T", -1.0)],
            &target,
            Default::default(),
        )
        .unwrap();
        // One multiplier node per relation, though `a` is the first term's node
        // in both: they are minted one per cell.
        let mults = model.multiplier_mesh();
        let (m0, m1) = (
            mults.node(0, 0, 0).unwrap().id(),
            mults.node(0, 1, 0).unwrap().id(),
        );
        assert_ne!(m0, m1);

        // `a` keys both relations → ambiguous.
        assert!(model.constraint_rhs(&[(a.id(), 1.0)]).is_err());
        // `b` keys only the first relation → resolves to m0.
        let rhs = model.constraint_rhs(&[(b.id(), 1.0)]).unwrap();
        assert_eq!(rhs.value(m0, IMPOSED).unwrap(), 1.0);
        assert_eq!(rhs.value(m1, IMPOSED).unwrap(), 0.0);

        // Keying by *index* sidesteps the ambiguity: relation 1 → m1.
        let by_idx = model.constraint_rhs_by_index(&[(1, 4.0)]).unwrap();
        assert_eq!(by_idx.value(m1, IMPOSED).unwrap(), 4.0);
        assert_eq!(by_idx.value(m0, IMPOSED).unwrap(), 0.0);
    }

    /// `constraint_rhs_by_index` writes `g` at the relation's multiplier node and
    /// rejects an out-of-range index.
    #[test]
    fn constraint_rhs_by_index_writes_and_bounds_checks() {
        let coords = Handle::new(Coords::new(1).unwrap());
        let a = Node::create_in(coords.clone(), &[0.0]).unwrap();
        let imposed =
            Mesh::from_submesh(SubMesh::poi1_from_nodes(std::slice::from_ref(&a)).unwrap());
        let target = target_conduction(&coords, &a);
        let dirichlet = model::dirichlet(&imposed, &target, "T", Default::default()).unwrap();

        let mult_id = dirichlet.multiplier_mesh().node(0, 0, 0).unwrap().id();
        let rhs = dirichlet.constraint_rhs_by_index(&[(0, 2.0)]).unwrap();
        assert_eq!(rhs.value(mult_id, "imposed").unwrap(), 2.0);
        // Only one relation (index 0) → index 1 is out of range.
        assert!(dirichlet.constraint_rhs_by_index(&[(1, 2.0)]).is_err());
    }
}
