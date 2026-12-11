//! Scalar diffusion — the cell-wise stiffness `K_ij = ∫ ∇N_i · K · ∇N_j dx`
//! and its mass term, for one scalar unknown.
//!
//! Heat conduction and Fickian diffusion are the same operator, `−∇·(K ∇u)`,
//! with a capacity term: they differ only by the names they declare and by the
//! coefficient of their mass matrix. [`ScalarDiffusion`] writes the physics once,
//! and its [`Quantity`] gives the names:
//!
//! | quantity | primal | dual | gradient read | flux written | diffusivity | mass coefficient |
//! |---|---|---|---|---|---|---|
//! | heat | `T` | `q` | `grad_T_x…` | `flux_x…` | `k` | `rho · cp` |
//! | species `H2` | `c_H2` | `j_H2` | `grad_c_H2_x…` | `j_H2_x…` | `D_H2` | `poro` |
//!
//! "Scalar" qualifies the unknown, not the diffusivity: under an orthotropic or
//! anisotropic symmetry, `K` is a tensor.
//!
//! As in Fourier's and Fick's laws, the physical flux is `−K·∇u`; what is stored
//! is the **weak-form** flux `K·∇u`, so that `∫ Bᵀ·flux = K·u` and the behaviour
//! matches the stiffness in the linear case.
//!
//! ## Every name of a species carries it
//!
//! A diffusion problem rarely has one diffusing species, and two of them share
//! neither their concentration, their flux, nor their diffusivity. The species
//! is therefore **named at construction** and carried by every quantity that
//! belongs to it:
//!
//! ```text
//! species "H2"      primal  c_H2        dual  j_H2
//!                   material D_H2  (D_H2_1, D_H2_11, … when oriented)
//!                   behaviour  grad_c_H2_x → j_H2_x
//! ```
//!
//! Two species then live on the **same mesh** without colliding — their DOFs are
//! distinct names, so the assembler puts them side by side with no special case.
//!
//! What is **not** suffixed is what belongs to the medium rather than to the
//! species: the storage coefficient `poro` and the material axes `V1X`, `V1Y`, …
//! A porous solid has one porosity and one weaving frame, whatever diffuses
//! through it.
//!
//! The nature of a species' diffusion is [`Physics::Diffusion`], not `Thermal`:
//! sharing an operator is not sharing a physics, and a coupled thermo-diffusive
//! model must be able to select one without dragging in the other.
//!
//! ## The diffusivity
//!
//! It obeys any [`MaterialSymmetry`], under the prefix
//! [`coefficient`](Quantity::coefficient) of the quantity (`k`, `D_H2`):
//!
//! | symmetry | material components |
//! |---|---|
//! | isotropic | `k` |
//! | orthotropic | `k_1`, `k_2`, `k_3` + the material axes |
//! | anisotropic | `k_11 … k_33` (symmetric) + the material axes |
//!
//! The transient term is the mass matrix, `∫ c Nᵢ Nⱼ`, its coefficient `c` the
//! product of the quantity's [`mass_components`](Quantity::mass_components): the
//! volumetric heat capacity `ρ·c_p`, or the storage coefficient `poro` — the
//! porosity for a species diffusing through a porous solid. They are optional:
//! a steady assembly never asks for them.

use crate::containers::element_field::SubElementField;
use crate::containers::field::ABSENT_COMPONENT;
use crate::containers::finite_element_space::SubFiniteElementSpace;
use crate::containers::model::SubModel;
use crate::error::{PyrucastError, Result};
use crate::handle::Handle;
use crate::models::kernel::{gradient_matrix, gradient_vector, value_matrix, GradientCoefficient};
use crate::models::symmetry::{self, MaterialSymmetry};
use crate::models::{
    no_kernel, BehaviorRules, BehaviorSubModel, CellGeom, ElementLayout, KernelState, MatrixKind,
    Physics, StrainOperator, SubModelKind, ZoneLayout,
};
use serde::{Deserialize, Serialize};

/// Axis suffixes of the vector components, indexed by spatial direction.
const AXES: [&str; 3] = ["x", "y", "z"];

/// The most components a mass coefficient is the product of (`rho`, `cp`).
const MAX_MASS_COMPONENTS: usize = 2;

/// What diffuses: it names the unknown, its dual, the gradient the law reads,
/// the flux it writes and the coefficients the material carries.
///
/// ```
/// # use pyrucast::models::scalar_diffusion::Quantity;
/// let heat = Quantity::Heat;
/// assert_eq!((heat.primal(), heat.dual()), ("T".to_string(), "q".to_string()));
/// // The species names everything that belongs to it.
/// let h2 = Quantity::Species("H2".into());
/// assert_eq!((h2.primal(), h2.dual()), ("c_H2".to_string(), "j_H2".to_string()));
/// assert_eq!(h2.coefficient(), "D_H2");
/// ```
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Quantity {
    /// Heat: temperature `T`, heat flow `q`.
    Heat,
    /// One named species: concentration `c_<species>`, mass flow `j_<species>`.
    Species(String),
}

impl Quantity {
    /// The unknown: `T`, or `c_<species>`.
    ///
    /// ```
    /// # use pyrucast::models::scalar_diffusion::Quantity;
    /// // The name a border law or a constraint must cite to couple to it.
    /// assert_eq!(Quantity::Heat.primal(), "T");
    /// assert_eq!(Quantity::Species("H2".into()).primal(), "c_H2");
    /// ```
    pub fn primal(&self) -> String {
        match self {
            Self::Heat => "T".to_string(),
            Self::Species(species) => format!("c_{species}"),
        }
    }

    /// The dual row: `q`, or `j_<species>`.
    ///
    /// ```
    /// # use pyrucast::models::scalar_diffusion::Quantity;
    /// assert_eq!(Quantity::Heat.dual(), "q");
    /// assert_eq!(Quantity::Species("H2".into()).dual(), "j_H2");
    /// ```
    pub fn dual(&self) -> String {
        match self {
            Self::Heat => "q".to_string(),
            Self::Species(species) => format!("j_{species}"),
        }
    }

    /// The gradient the law reads, one component per axis — what
    /// [`gradient`](fn@crate::ops::element_field::gradient) names the gradient
    /// of the [`primal`](Self::primal).
    ///
    /// ```
    /// # use pyrucast::models::scalar_diffusion::Quantity;
    /// assert_eq!(Quantity::Heat.gradient_names(2), ["grad_T_x", "grad_T_y"]);
    /// assert_eq!(Quantity::Species("H2".into()).gradient_names(1), ["grad_c_H2_x"]);
    /// ```
    pub fn gradient_names(&self, space_dim: usize) -> Vec<String> {
        let primal = self.primal();
        AXES[..space_dim]
            .iter()
            .map(|axis| format!("grad_{primal}_{axis}"))
            .collect()
    }

    /// The weak-form flux the law writes, one component per axis: `flux_*` for
    /// heat, and for a species the name of its dual, so that a model carrying
    /// both conduction and diffusion keeps two unambiguous flux fields.
    ///
    /// ```
    /// # use pyrucast::models::scalar_diffusion::Quantity;
    /// assert_eq!(Quantity::Heat.flux_names(2), ["flux_x", "flux_y"]);
    /// assert_eq!(Quantity::Species("H2".into()).flux_names(2), ["j_H2_x", "j_H2_y"]);
    /// ```
    pub fn flux_names(&self, space_dim: usize) -> Vec<String> {
        let prefix = match self {
            Self::Heat => "flux".to_string(),
            Self::Species(_) => self.dual(),
        };
        AXES[..space_dim]
            .iter()
            .map(|axis| format!("{prefix}_{axis}"))
            .collect()
    }

    /// The prefix of the diffusivity contract: `k`, or `D_<species>` — followed
    /// by the direction index when oriented (`k_1`, `D_H2_11`).
    ///
    /// ```
    /// # use pyrucast::models::scalar_diffusion::Quantity;
    /// assert_eq!(Quantity::Heat.coefficient(), "k");
    /// assert_eq!(Quantity::Species("H2".into()).coefficient(), "D_H2");
    /// ```
    pub fn coefficient(&self) -> String {
        match self {
            Self::Heat => "k".to_string(),
            Self::Species(species) => format!("D_{species}"),
        }
    }

    /// The material components whose product is the coefficient of the mass
    /// matrix: the density and the specific heat, or the storage coefficient.
    ///
    /// ```
    /// # use pyrucast::models::scalar_diffusion::Quantity;
    /// assert_eq!(Quantity::Heat.mass_components(), ["rho", "cp"]);
    /// assert_eq!(Quantity::Species("H2".into()).mass_components(), ["poro"]);
    /// ```
    pub fn mass_components(&self) -> &'static [&'static str] {
        match self {
            Self::Heat => &["rho", "cp"],
            Self::Species(_) => &["poro"],
        }
    }

    /// The physics nature: thermal, or diffusion.
    ///
    /// ```
    /// # use pyrucast::models::scalar_diffusion::Quantity;
    /// # use pyrucast::models::Physics;
    /// assert_eq!(Quantity::Heat.physics(), &[Physics::Thermal]);
    /// assert_eq!(Quantity::Species("H2".into()).physics(), &[Physics::Diffusion]);
    /// ```
    pub fn physics(&self) -> &'static [Physics] {
        match self {
            Self::Heat => &[Physics::Thermal],
            Self::Species(_) => &[Physics::Diffusion],
        }
    }

    /// The sub-model's label: `HeatConduction`, or `Fick`.
    ///
    /// ```
    /// # use pyrucast::models::scalar_diffusion::Quantity;
    /// assert_eq!(Quantity::Heat.label(), "HeatConduction");
    /// assert_eq!(Quantity::Species("H2".into()).label(), "Fick");
    /// ```
    pub fn label(&self) -> &'static str {
        match self {
            Self::Heat => "HeatConduction",
            Self::Species(_) => "Fick",
        }
    }
}

/// The diffusion of one scalar [`Quantity`] on an FE subspace. The unknown is
/// a scalar; the diffusivity `K` may be a tensor, by `symmetry`. Material data
/// is supplied at assembly time, not stored here.
///
/// ```
/// # use pyrucast::aggregate::Aggregate;
/// # use pyrucast::atoms::{ElementType, Node};
/// # use pyrucast::containers::finite_element_space::FiniteElementSpace;
/// # use pyrucast::containers::mesh::{Mesh, SubMesh};
/// # use pyrucast::coords::Coords;
/// # use pyrucast::handle::Handle;
/// # use pyrucast::models::scalar_diffusion::{Quantity, ScalarDiffusion};
/// # use pyrucast::models::symmetry::MaterialSymmetry;
/// # use pyrucast::models::SubModelKind;
/// # let coords = Handle::new(Coords::new(2).unwrap());
/// # let n: Vec<Node> = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]
/// #     .iter().map(|p| Node::create_in(coords.clone(), p).unwrap()).collect();
/// # let mut sm = SubMesh::new(coords.clone(), ElementType::TRI3);
/// # sm.add_cell(&[n[0].id(), n[1].id(), n[2].id()])?;
/// # let fes = FiniteElementSpace::lagrange1(&Mesh::from_submesh(sm))?;
/// # let zone = fes.get(0)?;
/// let heat = ScalarDiffusion::new(zone.clone(), MaterialSymmetry::Isotropic, Quantity::Heat)?;
/// assert_eq!(heat.primal_vars(), ["T"]);
/// assert_eq!(heat.material_components(), ["k"]);
/// // The species names everything: the concentration, the flux, the diffusivity.
/// let h2 = Quantity::Species("H2".into());
/// let fick = ScalarDiffusion::new(zone.clone(), MaterialSymmetry::Orthotropic, h2)?;
/// assert_eq!(fick.dual_vars(), ["j_H2"]);
/// assert_eq!(fick.material_components(), ["D_H2_1", "D_H2_2", "D_H2_3", "V1X", "V1Y"]);
/// # Ok::<(), pyrucast::PyrucastError>(())
/// ```
#[derive(Clone, Serialize, Deserialize)]
pub struct ScalarDiffusion {
    fespace: Handle<SubFiniteElementSpace>,
    symmetry: MaterialSymmetry,
    quantity: Quantity,
}

impl ScalarDiffusion {
    /// The diffusion of `quantity` on `fespace`, its diffusivity of
    /// `symmetry`. An orthotropic or anisotropic diffusivity carries its
    /// material axes through the material field (see [`crate::models::symmetry`]).
    ///
    /// An empty species is refused: it would give back the bare `c`/`j` the
    /// suffix exists to avoid.
    ///
    /// ```
    /// # use pyrucast::aggregate::Aggregate;
    /// # use pyrucast::atoms::{ElementType, Node};
    /// # use pyrucast::containers::finite_element_space::FiniteElementSpace;
    /// # use pyrucast::containers::mesh::{Mesh, SubMesh};
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # use pyrucast::models::scalar_diffusion::{Quantity, ScalarDiffusion};
    /// # use pyrucast::models::symmetry::MaterialSymmetry;
    /// # let coords = Handle::new(Coords::new(2).unwrap());
    /// # let n: Vec<Node> = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]
    /// #     .iter().map(|p| Node::create_in(coords.clone(), p).unwrap()).collect();
    /// # let mut sm = SubMesh::new(coords.clone(), ElementType::TRI3);
    /// # sm.add_cell(&[n[0].id(), n[1].id(), n[2].id()])?;
    /// # let fes = FiniteElementSpace::lagrange1(&Mesh::from_submesh(sm))?;
    /// # let zone = fes.get(0)?;
    /// let empty = Quantity::Species(String::new());
    /// assert!(ScalarDiffusion::new(zone, MaterialSymmetry::Isotropic, empty).is_err());
    /// # Ok::<(), pyrucast::PyrucastError>(())
    /// ```
    pub fn new(
        fespace: Handle<SubFiniteElementSpace>,
        symmetry: MaterialSymmetry,
        quantity: Quantity,
    ) -> Result<Self> {
        if quantity == Quantity::Species(String::new()) {
            return Err(PyrucastError::Message(
                "Fick: a diffusing species must be named — its concentration, flux and \
                 diffusivity all carry the name (`c_H2`, `j_H2`, `D_H2`), which is what lets \
                 two species share a mesh"
                    .into(),
            ));
        }
        Ok(Self {
            fespace,
            symmetry,
            quantity,
        })
    }

    /// The dimension of the space, for the names; the kernels read it in
    /// [`CellGeom`].
    fn space_dim(&self) -> usize {
        self.fespace.read().space_dim()
    }
}

impl SubModelKind for ScalarDiffusion {
    fn label(&self) -> &'static str {
        self.quantity.label()
    }

    fn fespace(&self) -> Option<&Handle<SubFiniteElementSpace>> {
        Some(&self.fespace)
    }

    fn primal_vars(&self) -> Vec<String> {
        vec![self.quantity.primal()]
    }

    fn dual_vars(&self) -> Vec<String> {
        vec![self.quantity.dual()]
    }

    fn physics(&self) -> &'static [Physics] {
        self.quantity.physics()
    }

    fn as_behavior(&self) -> Option<&dyn BehaviorRules> {
        Some(self)
    }

    /// The symmetry of the diffusivity.
    fn detail(&self) -> String {
        self.symmetry.to_string()
    }

    /// The contract of the symmetry in this space, the diffusivity under the
    /// quantity's [`coefficient`](Quantity::coefficient) — disjoint component
    /// sets, so an isotropic and an orthotropic zone resolve separately on one
    /// mesh (see [`crate::ops::matrix::assemble_kind`]). The material axes
    /// `V1X…V2Z` keep their bare names: they are the medium's frame.
    fn material_components(&self) -> Vec<String> {
        symmetry::transport_contract(
            self.symmetry,
            self.space_dim(),
            &self.quantity.coefficient(),
        )
    }

    /// The [`mass_components`](Quantity::mass_components) — required only by
    /// the mass matrix, never by the diffusion assembly.
    fn optional_material_components(&self) -> &'static [&'static str] {
        self.quantity.mass_components()
    }

    fn matrices(&self) -> &'static [MatrixKind] {
        &[MatrixKind::Stiffness, MatrixKind::Mass]
    }

    /// Linear diffusion: the consistent tangent **is** the stiffness.
    fn tangent_is_stiffness(&self) -> bool {
        true
    }

    fn element_matrix(
        &self,
        kind: MatrixKind,
        geoms: &[CellGeom],
        material: &SubElementField,
        lay: &ElementLayout,
        inputs: &KernelState,
        ke: &mut [f64],
    ) -> Result<()> {
        match (kind, inputs) {
            (MatrixKind::Stiffness, _) => self.element_stiffness(&geoms[0], material, lay, ke),
            (MatrixKind::Mass, _) => self.element_mass(&geoms[0], material, lay, ke),
            (kind, _) => Err(no_kernel(self.label(), kind)),
        }
    }

    /// `Bᵀ` applied to the weak-form flux, `∫ ∇N_i · flux dx` — identical to
    /// [`divergence`](fn@crate::ops::node_field::divergence) of the flux
    /// vector. Single dual variable, so `fe[i]` per node.
    fn internal_force_reads(&self) -> Vec<String> {
        self.quantity.flux_names(self.space_dim())
    }

    fn internal_force_element(
        &self,
        geoms: &[CellGeom],
        stress: &SubElementField,
        lay: &[u32],
        _material: &SubElementField,
        _mat: &[u32],
        fe: &mut [f64],
    ) -> Result<()> {
        let geom = &geoms[0];
        gradient_vector(geom, |g, a| stress.row(geom.cell, g)[lay[a] as usize], fe)
    }
}

/// The cell kernels [`SubModelKind::element_matrix`] dispatches to, one per
/// matrix kind.
impl ScalarDiffusion {
    /// `∫ ∇Nᵀ K ∇N`, with `K` read at the Gauss point — the constants and the
    /// material axes of an oriented diffusivity as much as an isotropic scalar:
    /// a material field may vary inside a cell, and the law reads it there. The
    /// zone resolved the names once: this reads `lay.material`, never a name.
    fn element_stiffness(
        &self,
        geom: &CellGeom,
        material: &SubElementField,
        lay: &ElementLayout,
        ke: &mut [f64],
    ) -> Result<()> {
        let oriented = self.symmetry.has_frame();
        gradient_matrix(
            geom,
            |g| {
                let row = material.row(geom.cell, g);
                Ok(if oriented {
                    GradientCoefficient::Tensor(symmetry::transport_tensor_from(
                        |k| row[lay.material[k] as usize],
                        self.symmetry,
                        geom.space_dim,
                    )?)
                } else {
                    GradientCoefficient::Scalar(row[lay.material[0] as usize])
                })
            },
            ke,
        )
    }

    /// `∫ c Nᵀ N`, `c` the product of the
    /// [`mass_components`](Quantity::mass_components) read at the Gauss point.
    fn element_mass(
        &self,
        geom: &CellGeom,
        material: &SubElementField,
        lay: &ElementLayout,
        ke: &mut [f64],
    ) -> Result<()> {
        // The mass components are the optional ones of the contract, in order:
        // the diffusion assembly never asks for them, the mass cannot do
        // without.
        let names = self.quantity.mass_components();
        let mut slots = [0_usize; MAX_MASS_COMPONENTS];
        for (k, name) in names.iter().enumerate() {
            slots[k] = match lay.optional_material[k] {
                ABSENT_COMPONENT => {
                    return Err(PyrucastError::Message(format!(
                        "{} mass matrix: material component `{name}` is required",
                        self.label()
                    )))
                }
                i => i as usize,
            };
        }
        let slots = &slots[..names.len()];
        value_matrix(
            geom,
            |g| {
                let row = material.row(geom.cell, g);
                slots.iter().map(|&s| row[s]).product()
            },
            ke,
        );
        Ok(())
    }
}

impl BehaviorSubModel for ScalarDiffusion {
    fn strain_operator(&self) -> StrainOperator {
        StrainOperator::Gradient
    }

    fn deformation_reads(&self) -> Vec<String> {
        self.quantity.gradient_names(self.space_dim())
    }

    fn behavior_output_components(&self) -> Vec<String> {
        self.quantity.flux_names(self.space_dim())
    }

    /// The linear law at one Gauss point: the weak-form flux `K·∇u`.
    fn integrate_point(
        &self,
        geom: &CellGeom,
        _g: usize,
        lay: &ZoneLayout,
        _start: &[f64],
        end: &[f64],
        material: &[f64],
        _dt: f64,
        out: &mut [f64],
    ) -> Result<()> {
        let space_dim = geom.space_dim;
        let k3 = symmetry::transport_tensor_from(
            |k| material[lay.material[k] as usize],
            self.symmetry,
            space_dim,
        )?;
        for a in 0..space_dim {
            let mut acc = 0.0;
            for b in 0..space_dim {
                acc += k3[(a, b)] * end[lay.deformation[b] as usize];
            }
            out[a] = acc;
        }
        Ok(())
    }
}

// ─── Unit tests ────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    /// The rest state of `d` on its material — the `start` of a first step,
    /// which the behaviour operator materializes for a caller who has none.
    fn rest<B: BehaviorSubModel>(b: &B, mat: &Handle<SubElementField>) -> Handle<SubElementField> {
        Handle::new(b.initial_state(&mat.read()).unwrap())
    }
    use crate::aggregate::Aggregate;
    use crate::atoms::{ElementType, Node};
    use crate::containers::field::SubField;
    use crate::containers::finite_element_space::FiniteElementSpace;
    use crate::containers::mesh::{Mesh, SubMesh};
    use crate::coords::Coords;
    use crate::handle::Handle;

    /// Heat conduction on a single SEG2 of length `L`.
    fn seg2_hc(length: f64) -> ScalarDiffusion {
        let coords = Handle::new(Coords::new(1).unwrap());
        let a = Node::create_in(coords.clone(), &[0.0]).unwrap();
        let b = Node::create_in(coords.clone(), &[length]).unwrap();
        let mut mesh = Mesh::from_submesh(SubMesh::new(coords, ElementType::SEG2));
        mesh.add_cell(&[a.id(), b.id()]).unwrap();
        let fes = FiniteElementSpace::lagrange1(&mesh).unwrap();
        ScalarDiffusion::new(
            fes.get(0).unwrap(),
            MaterialSymmetry::Isotropic,
            Quantity::Heat,
        )
        .unwrap()
    }

    /// COMP on a linear law returns the weak-form flux `k·∇T` — the exact
    /// quantity the assembled stiffness integrates (`∫ Bᵀ·flux = K·T`). The
    /// deformation input (`grad_T_x`) is what [`crate::ops::element_field::gradient`]
    /// produces from a nodal temperature; here it is set directly.
    #[test]
    fn integrate_behavior_returns_weak_form_flux() {
        let hc = seg2_hc(2.0);
        let grad = 1.5; // e.g. ΔT / L = 3 / 2
        let k = 1.5;

        let mut def =
            SubElementField::new(hc.fespace.clone(), Quantity::Heat.gradient_names(1)).unwrap();
        def.set_uniform("grad_T_x", grad).unwrap();
        let def = Handle::new(def);

        let mut mat = SubElementField::new(hc.fespace.clone(), vec!["k".to_string()]).unwrap();
        mat.set_uniform("k", k).unwrap();
        let mat = Handle::new(mat);

        let flux = hc
            .integrate_behavior(&rest(&hc, &mat), &def, &mat, 0.0)
            .unwrap();
        assert_eq!(flux.components(), &["flux_x".to_string()]);
        let expected = k * grad;
        for g in 0..flux.gauss_count() {
            assert!((flux.value(0, g, "flux_x").unwrap() - expected).abs() < 1e-12);
        }
    }
}

crate::physics_operator! {
    /// Heat-conduction `Model` spanning **every** subspace of `fespace` — one
    /// [`SubModel::ScalarDiffusion`] of heat per [`SubFiniteElementSpace`].
    ///
    /// This is the parent-level operator (see `CONVENTIONS.md`): it consumes the
    /// FE-space *parent* and returns a `Model`, so the caller never builds a
    /// `SubModel` by hand. A single-subspace `fespace` yields the unit case; several
    /// subspaces yield one zone each. Compose heterogeneous physics with `union`
    /// (Python `|`).
    ///
    /// `symmetry` selects the conductivity the material field must carry: the
    /// scalar `k`, the principal `k_1…` (orthotropic) or the symmetric tensor
    /// `k_11…` (anisotropic), the two oriented ones with the material axes. It
    /// is supplied at assembly time.
    ///
    /// ```
    /// # use pyrucast::aggregate::Aggregate;
    /// # use pyrucast::atoms::{ElementType, Node};
    /// # use pyrucast::containers::finite_element_space::FiniteElementSpace;
    /// # use pyrucast::containers::mesh::{Mesh, SubMesh};
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # use pyrucast::models::symmetry::MaterialSymmetry;
    /// # use pyrucast::ops::model;
    /// # let coords = Handle::new(Coords::new(2).unwrap());
    /// # let n: Vec<Node> = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]
    /// #     .iter().map(|p| Node::create_in(coords.clone(), p).unwrap()).collect();
    /// # let mut sm = SubMesh::new(coords.clone(), ElementType::TRI3);
    /// # sm.add_cell(&[n[0].id(), n[1].id(), n[2].id()]).unwrap();
    /// # let fes = FiniteElementSpace::lagrange1(&Mesh::from_submesh(sm)).unwrap();
    /// // One sub-model per subspace: the model covers the **whole** FE space.
    /// let m = model::heat_conduction(&fes, MaterialSymmetry::Isotropic)?;
    /// assert_eq!(m.len(), fes.len());
    /// assert_eq!(m.primal_vars(), vec!["T".to_string()]);
    /// // An oriented conductivity reads its constants and its axes.
    /// let ortho = model::heat_conduction(&fes, MaterialSymmetry::Orthotropic)?;
    /// let reads = ortho.get(0).unwrap().read().material_components().unwrap();
    /// assert!(reads.contains(&"V1X".to_string()));
    /// # Ok::<(), pyrucast::PyrucastError>(())
    /// ```
    pub fn heat_conduction(fespace, symmetry: MaterialSymmetry = MaterialSymmetry::Isotropic) via SubModel::heat_conduction;
    python: "Heat conduction, spanning every subspace of `fespace`.\n\nThe unknown is the temperature `T`, the dual row the heat flow `q`. Compose\nheterogeneous physics with `|`:\n`model.heat_conduction(fes) | model.dirichlet(...)`.\n\n# Parameters\n\n- `fespace`: the FE space; one sub-model per subspace.\n- `symmetry`: the conductivity the material field must carry:\n  `\"isotropic\"` (the scalar `k`), `\"orthotropic\"` (the principal\n  `k_1, k_2, k_3`) or `\"anisotropic\"` (the symmetric tensor `k_11 … k_33`).\n  The two oriented ones also require the material axes — `V1X, V1Y` in 2-D,\n  `V1X…V1Z, V2X…V2Z` in 3-D.\n\n# Returns\n\nA `Model` with one sub-model per subspace of `fespace`; the material is\nsupplied at assembly time.\n\n# Raises\n\n`ValueError` for an unknown `symmetry`."
}

crate::physics_operator! {
    /// Fickian-diffusion `Model` of one named `species`, spanning **every**
    /// subspace of `fespace` — one [`SubModel::ScalarDiffusion`] of the species per
    /// [`SubFiniteElementSpace`].
    /// Parent-level operator.
    ///
    /// Every name carries the species: DOFs `c_<species>` / `j_<species>`, the
    /// diffusivity `D_<species>`. `symmetry` selects the diffusivity the
    /// material field must carry: `D_<species>`, the principal `D_<species>_1…`
    /// (orthotropic) or the symmetric tensor `D_<species>_11…` (anisotropic),
    /// the two oriented ones with the material axes. It is supplied at assembly
    /// time.
    ///
    /// ```
    /// # use pyrucast::aggregate::Aggregate;
    /// # use pyrucast::atoms::{ElementType, Node};
    /// # use pyrucast::containers::finite_element_space::FiniteElementSpace;
    /// # use pyrucast::containers::mesh::{Mesh, SubMesh};
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # use pyrucast::models::symmetry::MaterialSymmetry;
    /// # use pyrucast::ops::model;
    /// # let coords = Handle::new(Coords::new(2).unwrap());
    /// # let n: Vec<Node> = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]
    /// #     .iter().map(|p| Node::create_in(coords.clone(), p).unwrap()).collect();
    /// # let mut sm = SubMesh::new(coords.clone(), ElementType::TRI3);
    /// # sm.add_cell(&[n[0].id(), n[1].id(), n[2].id()]).unwrap();
    /// # let fes = FiniteElementSpace::lagrange1(&Mesh::from_submesh(sm)).unwrap();
    /// let m = model::fick(&fes, "H2", MaterialSymmetry::Isotropic)?;
    /// assert_eq!(m.primal_vars(), vec!["c_H2".to_string()]);
    /// let ortho = model::fick(&fes, "H2", MaterialSymmetry::Orthotropic)?;
    /// assert_eq!(ortho.dual_vars(), vec!["j_H2".to_string()]);
    /// # Ok::<(), pyrucast::PyrucastError>(())
    /// ```
    pub fn fick(fespace, species: &str, symmetry: MaterialSymmetry = MaterialSymmetry::Isotropic) via SubModel::fick;
    python: "Fickian diffusion of one named species, spanning every subspace of `fespace`.\n\nEvery name carries the species: the unknown is `c_<species>`, the dual row\n`j_<species>`, the diffusivity `D_<species>`, the reported flux\n`j_<species>_x…`. Two species therefore share a mesh without colliding. Its\nphysics nature is `\"diffusion\"`, so `model.filter(\"diffusion\")` isolates it\nfrom a thermal or mechanical model it is composed with.\n\n# Parameters\n\n- `fespace`: the FE space; one sub-model per subspace.\n- `species`: the name of the species, `\"H2\"` for `c_H2`.\n- `symmetry`: the diffusivity the material field must carry: `\"isotropic\"`\n  (`D_<species>`), `\"orthotropic\"` (`D_<species>_1 …`) or `\"anisotropic\"`\n  (the symmetric `D_<species>_11 …`), the oriented ones plus the material\n  axes `V1X, V1Y, …`. Those axes and the optional storage `poro` keep\n  **bare** names: they belong to the medium, not to what diffuses through it.\n\n# Returns\n\nA `Model` with one sub-model per subspace of `fespace`.\n\n# Raises\n\n`ValueError` for an unknown `symmetry`."
}
