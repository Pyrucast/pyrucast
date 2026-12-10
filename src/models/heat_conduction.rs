//! Linear heat-conduction physics — assembly of the cell-wise stiffness
//! `K_ij = ∫ k · ∇N_i · ∇N_j dx`.
//!
//! Primal variable `"T"` (temperature, columns), dual `"q"` (heat flux,
//! rows). The conductivity is read from a [`SubElementField`] component
//! named [`MATERIAL_COMPONENT`].

use crate::containers::element_field::SubElementField;
use crate::containers::field::ABSENT_COMPONENT;
use crate::containers::finite_element_space::SubFiniteElementSpace;
use crate::containers::matrix::DofOrdering;
use crate::containers::matrix::Symmetry;
use crate::containers::model::SubModel;
use crate::dump::DumpOptions;
use crate::error::Result;
use crate::handle::Handle;
use crate::models::kernel::{gradient_matrix, gradient_vector, value_matrix, GradientCoefficient};
use crate::models::owned_components;
use crate::models::symmetry::{self, MaterialSymmetry};
use crate::models::ElementLayout;
use crate::models::ZoneLayout;
use crate::models::{
    Behavior, CellGeom, Domain, MatrixLayout, Physics, StrainOperator, SubModelKind,
};
use serde::{Deserialize, Serialize};

/// Column DOF name (temperature).
///
/// ```
/// # use pyrucast::aggregate::Aggregate;
/// # use pyrucast::atoms::{ElementType, Node};
/// # use pyrucast::containers::element_field::SubElementField;
/// # use pyrucast::containers::finite_element_space::FiniteElementSpace;
/// # use pyrucast::containers::matrix::{DofOrdering};
/// # use pyrucast::containers::mesh::{Mesh, SubMesh};
/// # use pyrucast::coords::Coords;
/// # use pyrucast::handle::Handle;
/// # use pyrucast::models::kernel::assemble_block;
/// # use pyrucast::models::symmetry::MaterialSymmetry;
/// # let coords = Handle::new(Coords::new(2).unwrap());
/// # let n: Vec<Node> = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]
/// #     .iter().map(|p| Node::create_in(coords.clone(), p).unwrap()).collect();
/// # let mut sm = SubMesh::new(coords.clone(), ElementType::TRI3);
/// # sm.add_cell(&[n[0].id(), n[1].id(), n[2].id()]).unwrap();
/// # let fes = FiniteElementSpace::lagrange1(&Mesh::from_submesh(sm)).unwrap();
/// # let zone = fes.get(0).unwrap();
/// # let support = pyrucast::containers::mesh::SubMesh::to_poi1(&zone.read().submesh());
/// # let mat = Handle::new(SubElementField::from_uniform_per_component(
/// #     zone.clone(), vec!["k".into()], &[2.0]).unwrap());
/// # use pyrucast::models::heat_conduction;
/// // The conduction's primal: that is the name a border law or a constraint
/// // must cite to couple to it.
/// assert_eq!(heat_conduction::PRIMAL_VAR, "T");
/// # Ok::<(), pyrucast::PyrucastError>(())
/// ```
pub const PRIMAL_VAR: &str = "T";
/// Row DOF name (heat flux).
///
/// ```
/// # use pyrucast::aggregate::Aggregate;
/// # use pyrucast::atoms::{ElementType, Node};
/// # use pyrucast::containers::element_field::SubElementField;
/// # use pyrucast::containers::finite_element_space::FiniteElementSpace;
/// # use pyrucast::containers::matrix::{DofOrdering};
/// # use pyrucast::containers::mesh::{Mesh, SubMesh};
/// # use pyrucast::coords::Coords;
/// # use pyrucast::handle::Handle;
/// # use pyrucast::models::kernel::assemble_block;
/// # use pyrucast::models::symmetry::MaterialSymmetry;
/// # let coords = Handle::new(Coords::new(2).unwrap());
/// # let n: Vec<Node> = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]
/// #     .iter().map(|p| Node::create_in(coords.clone(), p).unwrap()).collect();
/// # let mut sm = SubMesh::new(coords.clone(), ElementType::TRI3);
/// # sm.add_cell(&[n[0].id(), n[1].id(), n[2].id()]).unwrap();
/// # let fes = FiniteElementSpace::lagrange1(&Mesh::from_submesh(sm)).unwrap();
/// # let zone = fes.get(0).unwrap();
/// # let support = pyrucast::containers::mesh::SubMesh::to_poi1(&zone.read().submesh());
/// # let mat = Handle::new(SubElementField::from_uniform_per_component(
/// #     zone.clone(), vec!["k".into()], &[2.0]).unwrap());
/// # use pyrucast::models::heat_conduction;
/// assert_eq!(heat_conduction::DUAL_VAR, "q");
/// # Ok::<(), pyrucast::PyrucastError>(())
/// ```
pub const DUAL_VAR: &str = "q";
/// Required component on the material `SubElementField` (isotropic
/// conductivity).
///
/// ```
/// # use pyrucast::aggregate::Aggregate;
/// # use pyrucast::atoms::{ElementType, Node};
/// # use pyrucast::containers::element_field::SubElementField;
/// # use pyrucast::containers::finite_element_space::FiniteElementSpace;
/// # use pyrucast::containers::matrix::{DofOrdering};
/// # use pyrucast::containers::mesh::{Mesh, SubMesh};
/// # use pyrucast::coords::Coords;
/// # use pyrucast::handle::Handle;
/// # use pyrucast::models::kernel::assemble_block;
/// # use pyrucast::models::symmetry::MaterialSymmetry;
/// # let coords = Handle::new(Coords::new(2).unwrap());
/// # let n: Vec<Node> = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]
/// #     .iter().map(|p| Node::create_in(coords.clone(), p).unwrap()).collect();
/// # let mut sm = SubMesh::new(coords.clone(), ElementType::TRI3);
/// # sm.add_cell(&[n[0].id(), n[1].id(), n[2].id()]).unwrap();
/// # let fes = FiniteElementSpace::lagrange1(&Mesh::from_submesh(sm)).unwrap();
/// # let zone = fes.get(0).unwrap();
/// # let support = pyrucast::containers::mesh::SubMesh::to_poi1(&zone.read().submesh());
/// # let mat = Handle::new(SubElementField::from_uniform_per_component(
/// #     zone.clone(), vec!["k".into()], &[2.0]).unwrap());
/// # use pyrucast::models::heat_conduction;
/// // The isotropic conductivity. An orthotropic one needs more.
/// assert_eq!(heat_conduction::MATERIAL_COMPONENT, "k");
/// # Ok::<(), pyrucast::PyrucastError>(())
/// ```
pub const MATERIAL_COMPONENT: &str = "k";
/// Material contract returned by [`SubModelKind::material_components`] for the
/// isotropic default.
const MATERIAL_COMPONENTS: &[&str] = &[MATERIAL_COMPONENT];
/// Orthotropic conductivities plus the in-plane material axis (2-D).
const ORTHOTROPIC_2D: &[&str] = &["k_1", "k_2", "k_3", "V1X", "V1Y"];
/// Orthotropic conductivities plus the two material axes (3-D).
const ORTHOTROPIC_3D: &[&str] = &[
    "k_1", "k_2", "k_3", "V1X", "V1Y", "V1Z", "V2X", "V2Y", "V2Z",
];
/// The symmetric conductivity tensor plus the in-plane material axis (2-D).
const ANISOTROPIC_2D: &[&str] = &["k_11", "k_12", "k_13", "k_22", "k_23", "k_33", "V1X", "V1Y"];
/// The symmetric conductivity tensor plus the two material axes (3-D).
const ANISOTROPIC_3D: &[&str] = &[
    "k_11", "k_12", "k_13", "k_22", "k_23", "k_33", "V1X", "V1Y", "V1Z", "V2X", "V2Y", "V2Z",
];

/// Extra material components consumed **only** by the heat-capacity (mass)
/// matrix: density `rho` and specific heat `cp` (so the volumetric heat capacity
/// is `ρ·cp`). Optional — the conductivity assembly does not need them.
const CAPACITY_COMPONENTS: &[&str] = &["rho", "cp"];

/// Axis suffixes for the vector components of the deformation / flux at a
/// Gauss point, indexed by spatial direction (`x`, `y`, `z`).
const AXES: [&str; 3] = ["x", "y", "z"];

/// Deformation component names (`grad_T_x`, …), one per spatial direction —
/// the leading components of the behaviour-input field consumed by
/// [`SubModelKind::integrate_behavior`]. They match what
/// [`crate::ops::element_field::gradient`] names the gradient of a temperature field
/// whose component is [`PRIMAL_VAR`].
fn deformation_components(space_dim: usize) -> Vec<String> {
    (0..space_dim)
        .map(|a| format!("grad_{PRIMAL_VAR}_{}", AXES[a]))
        .collect()
}

/// Flux component names (`flux_x`, …), one per spatial direction. The value
/// stored is the **weak-form** flux `k·∇T` (such that `∫ Bᵀ·flux = K·T`,
/// hence the « COMP == stiffness » match in the linear case); the physical
/// Fourier flux is its opposite, `−k·∇T`.
fn flux_components(space_dim: usize) -> Vec<String> {
    (0..space_dim)
        .map(|a| format!("flux_{}", AXES[a]))
        .collect()
}

/// Linear heat conduction.
///
/// - primal variable: `"T"` (temperature, columns).
/// - dual variable:   `"q"` (heat flux row labels).
/// - Material data (conductivity `"k"`, …) is **not** stored here; it is
///   supplied at assembly time via [`crate::ops::matrix::stiffness`].
///
/// ```
/// # use pyrucast::aggregate::Aggregate;
/// # use pyrucast::atoms::{ElementType, Interpolation, Node};
/// # use pyrucast::containers::finite_element_space::FiniteElementSpace;
/// # use pyrucast::containers::mesh::{Mesh, SubMesh};
/// # use pyrucast::coords::Coords;
/// # use pyrucast::handle::Handle;
/// # use pyrucast::models::{Domain, SubModelKind};
/// # let coords = Handle::new(Coords::new(2).unwrap());
/// # let n: Vec<Node> = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]
/// #     .iter().map(|p| Node::create_in(coords.clone(), p).unwrap()).collect();
/// # let mut sm = SubMesh::new(coords.clone(), ElementType::TRI3);
/// # sm.add_cell(&n.iter().map(|x| x.id()).collect::<Vec<_>>()).unwrap();
/// # let maillage = Mesh::from_submesh(sm);
/// # let fes = FiniteElementSpace::lagrange1(&maillage).unwrap();
/// # let zone = fes.get(0).unwrap();
/// # use pyrucast::models::heat_conduction::{self, HeatConduction};
/// # use pyrucast::models::symmetry::MaterialSymmetry;
/// let hc = HeatConduction::new(zone.clone(), MaterialSymmetry::Isotropic);
/// assert_eq!(hc.primal_vars(), vec![heat_conduction::PRIMAL_VAR.to_string()]);
/// assert_eq!(hc.dual_vars(), vec![heat_conduction::DUAL_VAR.to_string()]);
/// # Ok::<(), pyrucast::PyrucastError>(())
/// ```
#[derive(Clone, Serialize, Deserialize)]
pub struct HeatConduction {
    pub(crate) fespace: Handle<SubFiniteElementSpace>,
    pub(crate) space_dim: usize,
    pub(crate) symmetry: MaterialSymmetry,
}

impl HeatConduction {
    /// Heat conduction on an FE subspace, with the given material symmetry. An
    /// orthotropic or anisotropic conductivity carries its material axes through
    /// the material field (see [`crate::models::symmetry`]). Its zone's POI1
    /// companion ([`SubMesh::to_poi1`](crate::containers::mesh::SubMesh::to_poi1))
    /// — the subspace's distinct nodes, shared
    /// with the node fields on that zone — is the row/col support of every
    /// assembled block.
    ///
    /// ```
    /// # use pyrucast::aggregate::Aggregate;
    /// # use pyrucast::atoms::{ElementType, Node};
    /// # use pyrucast::containers::finite_element_space::FiniteElementSpace;
    /// # use pyrucast::containers::mesh::{Mesh, SubMesh};
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # use pyrucast::models::symmetry::MaterialSymmetry;
    /// # let coords = Handle::new(Coords::new(2).unwrap());
    /// # let n: Vec<Node> = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]
    /// #     .iter().map(|p| Node::create_in(coords.clone(), p).unwrap()).collect();
    /// # let mut sm = SubMesh::new(coords.clone(), ElementType::TRI3);
    /// # sm.add_cell(&[n[0].id(), n[1].id(), n[2].id()]).unwrap();
    /// # let fes = FiniteElementSpace::lagrange1(&Mesh::from_submesh(sm)).unwrap();
    /// # let zone = fes.get(0).unwrap();
    /// # use pyrucast::models::heat_conduction::HeatConduction;
    /// # use pyrucast::models::Domain;
    /// let hc = HeatConduction::new(zone.clone(), MaterialSymmetry::Isotropic);
    /// assert_eq!(hc.material_components(), vec!["k".to_string()]);
    /// // An orthotropic conductivity reads its principal values and its axes.
    /// let ortho = HeatConduction::new(zone.clone(), MaterialSymmetry::Orthotropic);
    /// assert!(ortho.material_components().len() > 1);
    /// # Ok::<(), pyrucast::PyrucastError>(())
    /// ```
    pub fn new(fespace: Handle<SubFiniteElementSpace>, symmetry: MaterialSymmetry) -> Self {
        Self {
            space_dim: fespace.read().space_dim(),
            fespace,
            symmetry,
        }
    }
}

impl SubModelKind for HeatConduction {
    fn primal_vars(&self) -> Vec<String> {
        vec![PRIMAL_VAR.to_string()]
    }

    fn dual_vars(&self) -> Vec<String> {
        vec![DUAL_VAR.to_string()]
    }

    fn as_domain(&self) -> Option<&dyn Domain> {
        Some(self)
    }

    fn as_behavior(&self) -> Option<&dyn Behavior> {
        Some(self)
    }

    fn stiffness_layout(&self) -> Option<MatrixLayout> {
        Some(MatrixLayout {
            fespaces: vec![self.fespace.clone()],
            dual_vars: self.dual_vars(),
            primal_vars: self.primal_vars(),
            ordering: DofOrdering::NodesThenVars,
            symmetry: Symmetry::Full,
        })
    }

    /// The heat-capacity (mass) matrix shares the conductivity layout (same
    /// fespace, support, single `T` DOF per node) — only the kernel differs.
    fn mass_layout(&self) -> Option<MatrixLayout> {
        self.stiffness_layout()
    }

    /// Internal nodal fluxes `q_i = ∫ ∇N_i · flux dx` of one cell — `Bᵀ` applied
    /// to the weak-form flux, the scalar-transport counterpart of the
    /// continuum-mechanics default (and identical to
    /// [`crate::ops::node_field::divergence`](fn@crate::ops::node_field::divergence) of the
    /// flux vector). Single dual variable `q`, so `fe[i]` per node.
    fn internal_force_reads(&self) -> Vec<String> {
        flux_components(self.space_dim)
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

    /// Linear conduction: the consistent tangent **is** the conductivity.
    fn tangent_is_stiffness(&self) -> bool {
        true
    }

    fn physics(&self) -> &'static [Physics] {
        &[Physics::Thermal]
    }

    fn label(&self) -> &'static str {
        "HeatConduction"
    }

    fn render(&self, _opts: &DumpOptions) -> String {
        let primal = self.primal_vars().join(", ");
        let dual = self.dual_vars().join(", ");
        let n = self.fespace.read().submesh().read().node_index().len();
        format!(
            "SubModel<HeatConduction({})>\n  primal var(s): {primal}\n  \
             dual var(s):   {dual}\n  support: {n} node(s)",
            self.symmetry
        )
    }
}

impl Domain for HeatConduction {
    fn material_fespace(&self) -> Handle<SubFiniteElementSpace> {
        self.fespace.clone()
    }

    /// The contract of the symmetry in this space — disjoint component sets,
    /// so an isotropic and an orthotropic conduction zone resolve separately
    /// on one mesh (see [`crate::ops::matrix::assemble_kind`]).
    fn material_components(&self) -> Vec<String> {
        owned_components(match (self.symmetry, self.space_dim) {
            (MaterialSymmetry::Isotropic, _) => MATERIAL_COMPONENTS,
            (MaterialSymmetry::Orthotropic, 2) => ORTHOTROPIC_2D,
            (MaterialSymmetry::Orthotropic, _) => ORTHOTROPIC_3D,
            (MaterialSymmetry::Anisotropic, 2) => ANISOTROPIC_2D,
            (MaterialSymmetry::Anisotropic, _) => ANISOTROPIC_3D,
        })
    }

    /// `rho` + `cp` — required only by the heat-capacity (mass) matrix, never by
    /// the conductivity assembly.
    fn optional_material_components(&self) -> &'static [&'static str] {
        CAPACITY_COMPONENTS
    }

    /// `∫ ∇Nᵀ K ∇N`, with `K` read at the Gauss point — the constants and the
    /// material axes of an oriented conductivity as much as an isotropic scalar:
    /// a material field may vary inside a cell, and the law reads it there.
    fn element_matrix(
        &self,
        geoms: &[CellGeom],
        material: &SubElementField,
        lay: &ElementLayout,
        ke: &mut [f64],
    ) -> Result<()> {
        let geom = &geoms[0];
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

    /// `∫ ρ c_p Nᵀ N`, the heat capacity, `rho` and `cp` read at the Gauss point.
    fn element_mass(
        &self,
        geoms: &[CellGeom],
        material: &SubElementField,
        lay: &ElementLayout,
        ke: &mut [f64],
    ) -> Result<()> {
        // `rho` and `cp` are the two optional components of the conduction
        // contract (`CAPACITY_COMPONENTS`): the conductivity assembly never asks
        // for them, the capacity cannot do without.
        let slot = |slot: usize, what: &str| -> Result<usize> {
            match lay.optional_material[slot] {
                ABSENT_COMPONENT => Err(crate::error::PyrucastError::Message(format!(
                    "HeatConduction capacity matrix: material component `{}` ({what}) is required",
                    CAPACITY_COMPONENTS[slot]
                ))),
                i => Ok(i as usize),
            }
        };
        let (rho, cp) = (slot(0, "density")?, slot(1, "specific heat")?);
        let geom = &geoms[0];
        value_matrix(
            geom,
            |g| {
                let row = material.row(geom.cell, g);
                row[rho] * row[cp]
            },
            ke,
        );
        Ok(())
    }
}

impl Behavior for HeatConduction {
    fn behavior_fespace(&self) -> Handle<SubFiniteElementSpace> {
        self.fespace.clone()
    }

    fn behavior_output_components(&self) -> Vec<String> {
        flux_components(self.fespace.read().space_dim())
    }

    /// Linear constitutive law: weak-form flux = k·∇T at one Gauss point.
    /// (No internal-state variables — `VAR0`/`VAR1` are empty; a non-linear law
    /// would read trailing state components of `input` and write updated ones.)
    fn deformation_reads(&self) -> Vec<String> {
        deformation_components(self.space_dim)
    }

    fn strain_operator(&self) -> StrainOperator {
        StrainOperator::Gradient
    }

    fn integrate_point(
        &self,
        geom: &CellGeom,
        _g: usize,
        lay: &ZoneLayout,
        deformation: &[f64],
        _prev: &[f64],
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
                acc += k3[(a, b)] * deformation[lay.deformation[b] as usize];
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

    /// The rest state of `d` on its material — the `prev` of a first step,
    /// which the behaviour operator materializes for a caller who has none.
    fn rest<B: Behavior>(b: &B, mat: &Handle<SubElementField>) -> Handle<SubElementField> {
        Handle::new(b.initial_state(&mat.read()).unwrap())
    }
    use crate::aggregate::Aggregate;
    use crate::atoms::{ElementType, Node};
    use crate::containers::field::SubField;
    use crate::containers::finite_element_space::FiniteElementSpace;
    use crate::containers::mesh::{Mesh, SubMesh};
    use crate::coords::Coords;
    use crate::handle::Handle;

    /// HeatConduction on a single SEG2 of length `L`.
    fn seg2_hc(length: f64) -> HeatConduction {
        let coords = Handle::new(Coords::new(1).unwrap());
        let a = Node::create_in(coords.clone(), &[0.0]).unwrap();
        let b = Node::create_in(coords.clone(), &[length]).unwrap();
        let mut mesh = Mesh::from_submesh(SubMesh::new(coords, ElementType::SEG2));
        mesh.add_cell(&[a.id(), b.id()]).unwrap();
        let fes = FiniteElementSpace::lagrange1(&mesh).unwrap();
        HeatConduction::new(fes.get(0).unwrap(), MaterialSymmetry::Isotropic)
    }

    #[test]
    fn behavior_fespace_is_the_physics_fespace() {
        let hc = seg2_hc(1.0);
        let fe = hc.behavior_fespace();
        assert!(fe.same_object(&hc.fespace));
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

        let mut def = SubElementField::new(hc.fespace.clone(), deformation_components(1)).unwrap();
        def.set_uniform("grad_T_x", grad).unwrap();
        let def = Handle::new(def);

        let mut mat =
            SubElementField::new(hc.fespace.clone(), vec![MATERIAL_COMPONENT.to_string()]).unwrap();
        mat.set_uniform(MATERIAL_COMPONENT, k).unwrap();
        let mat = Handle::new(mat);

        let flux = hc
            .integrate_behavior(&def, &rest(&hc, &mat), &mat, 0.0)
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
    /// [`SubModel::HeatConduction`] per [`SubFiniteElementSpace`].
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
