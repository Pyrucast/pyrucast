//! The **continuum** — the modelling the four mechanical law families stand on.
//!
//! A physics of the continuum is two independent things: *how the medium is
//! discretised* — the strain-displacement operator `B`, the Voigt nomenclature,
//! the kinematic hypothesis, the element kernels that integrate `Bᵀ · B` — and
//! *which constitutive law* runs at the Gauss point. A [`Continuum`] holds
//! both: the modelling is written here once, and the law is a [`Law`], one
//! variant per family — [`elasticity`](crate::models::elasticity),
//! [`plasticity`](crate::models::plasticity),
//! [`damage`](crate::models::damage) and the laws compiled by
//! [`mfront`](crate::models::mfront), each in its own module, where it answers
//! what only the law knows.
//!
//! ## Axes
//!
//! Two hypotheses combine freely here and must not be confused:
//!
//! - the **kinematic** one ([`Kinematics`]) — plane stress, plane strain,
//!   axisymmetric, solid — which is a dimensional reduction, and
//! - the **material symmetry** ([`MaterialSymmetry`]) of the elastic
//!   constants — which every law of the continuum has, for its elastic part,
//!   and which each family restricts to the symmetries it reads.

pub mod elastic;
pub(crate) mod finite_strain;
pub mod internal_force;
pub mod material;
pub mod voigt;

use crate::containers::element_field::SubElementField;
use crate::containers::field::ABSENT_COMPONENT;
use crate::containers::finite_element_space::SubFiniteElementSpace;
use crate::containers::matrix::Symmetry;
use crate::error::{PyrucastError, Result};
use crate::handle::Handle;
use crate::models::damage::law::DamageLaw;
use crate::models::elasticity::law::ElasticLaw;
use crate::models::kernel::{
    gradient_matrix, require_nodal_basis, value_matrix, GradientCoefficient, MAX_CELL_DOFS,
    MAX_CELL_NODES,
};
use crate::models::mfront::MFrontLaw;
use crate::models::plasticity::law::PlasticLaw;
use crate::models::symmetry::{self, MaterialSymmetry};
use crate::models::tensor::{dual_name, primal_name};
use crate::models::tensor::{voigt_names, Kinematics};
use crate::models::{
    no_kernel, BehaviorRules, BehaviorSubModel, CellGeom, ElementLayout, KernelCell, KernelState,
    MatrixKind, MatrixLayout, Physics, StrainOperator, SubModelKind, TangentSource, ZoneLayout,
};
use crate::named::Named;
use crate::ops::element_field::StrainMeasure;
use nalgebra::Matrix3;
use serde::{Deserialize, Serialize};

use elastic::{OPTIONAL_COMPONENTS, RHO_SLOT};
use voigt::{b_matrix_into, voigt_size, VoigtRows};

/// A continuum on one FE subspace, under one law: its geometry, the kinematic
/// hypothesis under which strains are measured, the strain measure the law
/// reads, the symmetry of the elastic constants, and the [`Law`].
///
/// It is the sub-model of elasticity, plasticity and damage: their answers
/// are written here once, and what depends on the family is asked of the
/// law. The dimension of the space is not a member: the kinematics gives it.
///
/// ```
/// # use pyrucast::ops::element_field::StrainMeasure;
/// # use pyrucast::models::symmetry::MaterialSymmetry;
/// # use pyrucast::models::elasticity::law::ElasticLaw;
/// # use pyrucast::models::continuum::Law;
/// # use pyrucast::aggregate::Aggregate;
/// # use pyrucast::atoms::{ElementType, Node};
/// # use pyrucast::containers::finite_element_space::FiniteElementSpace;
/// # use pyrucast::containers::mesh::{Mesh, SubMesh};
/// # use pyrucast::coords::Coords;
/// # use pyrucast::handle::Handle;
/// # use pyrucast::models::continuum::Continuum;
/// # use pyrucast::models::tensor::Kinematics;
/// # let coords = Handle::new(Coords::new(2).unwrap());
/// # let n: Vec<Node> = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]
/// #     .iter().map(|p| Node::create_in(coords.clone(), p).unwrap()).collect();
/// # let mut sm = SubMesh::new(coords.clone(), ElementType::TRI3);
/// # sm.add_cell(&[n[0].id(), n[1].id(), n[2].id()])?;
/// # let fes = FiniteElementSpace::lagrange1(&Mesh::from_submesh(sm))?;
/// // The modelling names the strains the law reads.
/// let c = Continuum::new(fes.get(0)?, Kinematics::PlaneStress, StrainMeasure::Linear, MaterialSymmetry::Isotropic, Law::Elastic(ElasticLaw::Linear))?;
/// assert_eq!(c.strain_reads(), ["eps_xx", "eps_yy", "eps_zz", "eps_xy"]);
/// // And it refuses a kinematics impossible in that space.
/// assert!(Continuum::new(fes.get(0)?, Kinematics::Full3D, StrainMeasure::Linear, MaterialSymmetry::Isotropic, Law::Elastic(ElasticLaw::Linear)).is_err());
/// # Ok::<(), pyrucast::PyrucastError>(())
/// ```
#[derive(Clone, Serialize, Deserialize)]
pub struct Continuum {
    fespace: Handle<SubFiniteElementSpace>,
    kinematics: Kinematics,
    /// The strain measure the law reads — `linear`, or a large-transformation
    /// measure ([`new`](Self::new)).
    measure: StrainMeasure,
    /// The symmetry of the elastic constants, which every law of the
    /// continuum has.
    symmetry: MaterialSymmetry,
    law: Law,
}

impl Continuum {
    /// A continuum on `fespace` under `kinematics`, reading `measure`, with
    /// elastic constants of `symmetry` and the law `law`, validated. The
    /// errors name the family of the law (`Elasticity:`, …), and refuse:
    ///
    /// 1. elements that are a manifold in their space, not a solid;
    /// 2. a kinematics impossible in that space dimension;
    /// 3. a kinematics and a geometry that disagree, **either way**, about
    ///    axisymmetry — the `2πr` measure comes from the `Coords` while the
    ///    hoop row comes from the kinematics, so a mismatch would silently
    ///    pair a plane constitutive law with a revolved measure;
    /// 4. a measure the law does not read — the families of pyrucast read
    ///    `linear`, `green_lagrange` and `hencky` —, or Hencky under plane
    ///    stress, which leaves `C_zz` to the law;
    /// 5. a symmetry the family does not read: elasticity reads all three,
    ///    plasticity and damage the isotropic one.
    ///
    /// ```
    /// # use pyrucast::ops::element_field::StrainMeasure;
    /// # use pyrucast::models::symmetry::MaterialSymmetry;
    /// # use pyrucast::models::elasticity::law::ElasticLaw;
    /// # use pyrucast::models::plasticity::law::PlasticLaw;
    /// # use pyrucast::models::continuum::Law;
    /// # use pyrucast::aggregate::Aggregate;
    /// # use pyrucast::atoms::{ElementType, Node};
    /// # use pyrucast::containers::finite_element_space::FiniteElementSpace;
    /// # use pyrucast::containers::mesh::{Mesh, SubMesh};
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # use pyrucast::models::continuum::Continuum;
    /// # use pyrucast::models::tensor::Kinematics;
    /// # let coords = Handle::new(Coords::new(2).unwrap());
    /// # let n: Vec<Node> = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]
    /// #     .iter().map(|p| Node::create_in(coords.clone(), p).unwrap()).collect();
    /// # let mut sm = SubMesh::new(coords.clone(), ElementType::TRI3);
    /// # sm.add_cell(&[n[0].id(), n[1].id(), n[2].id()])?;
    /// # let fes = FiniteElementSpace::lagrange1(&Mesh::from_submesh(sm))?;
    /// let elastic = Law::Elastic(ElasticLaw::Linear);
    /// // The error names the family — here the kinematics and the space disagree.
    /// match Continuum::new(fes.get(0)?, Kinematics::Full3D, StrainMeasure::Linear, MaterialSymmetry::Isotropic, elastic.clone()) {
    ///     Err(e) => assert!(format!("{e}").starts_with("Elasticity:")),
    ///     Ok(_) => panic!("3-D kinematics in a 2-D space is refused"),
    /// }
    /// // F is no strain a law reads.
    /// assert!(Continuum::new(fes.get(0)?, Kinematics::PlaneStrain, StrainMeasure::Gradient, MaterialSymmetry::Isotropic, elastic).is_err());
    /// // Plasticity reads isotropic elastic constants only.
    /// let plastic = Law::Plastic(PlasticLaw::Perfect);
    /// assert!(Continuum::new(fes.get(0)?, Kinematics::PlaneStrain, StrainMeasure::Linear, MaterialSymmetry::Orthotropic, plastic).is_err());
    /// # Ok::<(), pyrucast::PyrucastError>(())
    /// ```
    pub fn new(
        fespace: Handle<SubFiniteElementSpace>,
        kinematics: Kinematics,
        measure: StrainMeasure,
        symmetry: MaterialSymmetry,
        law: Law,
    ) -> Result<Self> {
        let label = law.as_kind().label();
        let (space_dim, ref_dim, axisymmetric) = {
            let s = fespace.read();
            (s.space_dim(), s.ref_dim(), s.is_axisymmetric())
        };
        require_nodal_basis(&fespace, label)?;
        // On a manifold, `∂N_i/∂x_a` is the *tangent* gradient: `Bᵀ D B` would be
        // rank-deficient in the normal direction and silently meaningless.
        if ref_dim != space_dim {
            return Err(PyrucastError::Message(format!(
                "{label}: a {ref_dim}-D element in a {space_dim}-D space is a manifold, not a \
                 solid — a boundary mesh carries loads (flux, convection), and a bar or beam \
                 is a structural physics of its own (truss, frame, timoshenko)"
            )));
        }
        if !matches!(
            (space_dim, kinematics),
            (
                2,
                Kinematics::PlaneStress | Kinematics::PlaneStrain | Kinematics::Axisymmetric
            ) | (3, Kinematics::Full3D)
        ) {
            return Err(PyrucastError::Message(format!(
                "{label}: kinematics {kinematics:?} is incompatible with a {space_dim}-D space \
                 (2-D ⇒ plane_stress|plane_strain|axisymmetric, 3-D ⇒ full_3d)"
            )));
        }
        if axisymmetric != kinematics.is_axisymmetric() {
            return Err(PyrucastError::Message(if axisymmetric {
                format!(
                    "{label}: kinematics {kinematics:?} on an axisymmetric geometry — a body of \
                     revolution requires the `axisymmetric` kinematics (its integrals already \
                     carry the 2πr factor)"
                )
            } else {
                format!(
                    "{label}: the `axisymmetric` kinematics requires an axisymmetric geometry \
                     (build the Coords with Coords::axisymmetric)"
                )
            }));
        }
        let measures = law.as_kind().measures();
        if !measures.contains(&measure) {
            let names: Vec<String> = measures.iter().map(|m| format!("`{}`", m.name())).collect();
            return Err(PyrucastError::Message(format!(
                "{label}: `{}` is not a strain this law reads — it reads {}",
                measure.name(),
                names.join(", ")
            )));
        }
        if measure == StrainMeasure::Hencky && kinematics == Kinematics::PlaneStress {
            return Err(PyrucastError::Message(format!(
                "{label}: the Hencky measure ½ ln C needs C_zz, which plane stress leaves \
                 to the law — use plane_strain, or green_lagrange under plane stress"
            )));
        }
        let symmetries = law.as_kind().symmetries();
        if !symmetries.contains(&symmetry) {
            let names: Vec<String> = symmetries.iter().map(ToString::to_string).collect();
            return Err(PyrucastError::Message(format!(
                "{label}: elastic constants of {symmetry} symmetry are not read by this law \
                 — it reads {}",
                names.join(", ")
            )));
        }
        Ok(Self {
            fespace,
            kinematics,
            measure,
            symmetry,
            law,
        })
    }

    /// The strain measure the law reads — the choice a small-strain law makes
    /// to enter large transformations.
    ///
    /// Hooke, J2 or Mazars relate a strain to its dual without saying which:
    /// read on the Green–Lagrange `E` (small strains, large rotations) they
    /// write the second Piola–Kirchhoff `S`; read on the Hencky `H = ½ ln C`
    /// (large plastic strains) they write its dual `T`. Each pair is named for
    /// what it holds — `E_*` / `S_*`, `H_*` / `T_*` — never renamed `eps_*` /
    /// `sigma_*`, and the whole state stays on the reference configuration.
    ///
    /// ```
    /// # use pyrucast::models::symmetry::MaterialSymmetry;
    /// # use pyrucast::models::elasticity::law::ElasticLaw;
    /// # use pyrucast::models::continuum::Law;
    /// # use pyrucast::aggregate::Aggregate;
    /// # use pyrucast::atoms::{ElementType, Node};
    /// # use pyrucast::containers::finite_element_space::FiniteElementSpace;
    /// # use pyrucast::containers::mesh::{Mesh, SubMesh};
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # use pyrucast::models::continuum::Continuum;
    /// # use pyrucast::models::tensor::Kinematics;
    /// # use pyrucast::ops::element_field::StrainMeasure;
    /// # let coords = Handle::new(Coords::new(2).unwrap());
    /// # let n: Vec<Node> = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]
    /// #     .iter().map(|p| Node::create_in(coords.clone(), p).unwrap()).collect();
    /// # let mut sm = SubMesh::new(coords.clone(), ElementType::TRI3);
    /// # sm.add_cell(&[n[0].id(), n[1].id(), n[2].id()])?;
    /// # let fes = FiniteElementSpace::lagrange1(&Mesh::from_submesh(sm))?;
    /// let c = Continuum::new(fes.get(0)?, Kinematics::PlaneStrain, StrainMeasure::GreenLagrange, MaterialSymmetry::Isotropic, Law::Elastic(ElasticLaw::Linear))?;
    /// assert_eq!(c.measure(), StrainMeasure::GreenLagrange);
    /// // The law reads E and writes S: each component says what it holds.
    /// assert_eq!(c.strain_reads(), ["E_xx", "E_yy", "E_zz", "E_xy"]);
    /// assert_eq!(c.stress_names(), ["S_xx", "S_yy", "S_zz", "S_xy"]);
    /// # Ok::<(), pyrucast::PyrucastError>(())
    /// ```
    #[inline]
    pub fn measure(&self) -> StrainMeasure {
        self.measure
    }

    /// The FE subspace this modelling stands on.
    ///
    /// ```
    /// # use pyrucast::ops::element_field::StrainMeasure;
    /// # use pyrucast::models::symmetry::MaterialSymmetry;
    /// # use pyrucast::models::elasticity::law::ElasticLaw;
    /// # use pyrucast::models::continuum::Law;
    /// # use pyrucast::aggregate::Aggregate;
    /// # use pyrucast::atoms::{ElementType, Node};
    /// # use pyrucast::containers::finite_element_space::FiniteElementSpace;
    /// # use pyrucast::containers::mesh::{Mesh, SubMesh};
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # use pyrucast::models::continuum::Continuum;
    /// # use pyrucast::models::tensor::Kinematics;
    /// # let coords = Handle::new(Coords::new(2).unwrap());
    /// # let n: Vec<Node> = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]
    /// #     .iter().map(|p| Node::create_in(coords.clone(), p).unwrap()).collect();
    /// # let mut sm = SubMesh::new(coords.clone(), ElementType::TRI3);
    /// # sm.add_cell(&[n[0].id(), n[1].id(), n[2].id()])?;
    /// # let fes = FiniteElementSpace::lagrange1(&Mesh::from_submesh(sm))?;
    /// # let c = Continuum::new(fes.get(0)?, Kinematics::PlaneStress, StrainMeasure::Linear, MaterialSymmetry::Isotropic, Law::Elastic(ElasticLaw::Linear))?;
    /// // The subspace returned is the one it was given: a handle, cloned, not
    /// // a new subspace.
    /// assert_eq!(c.fespace().read().cell_count(), 1);
    /// # Ok::<(), pyrucast::PyrucastError>(())
    /// ```
    pub fn fespace(&self) -> &Handle<SubFiniteElementSpace> {
        &self.fespace
    }

    /// Dimension of the ambient space, which the kinematics gives: 2 for the
    /// plane and axisymmetric ones, 3 for the solid.
    ///
    /// ```
    /// # use pyrucast::ops::element_field::StrainMeasure;
    /// # use pyrucast::models::symmetry::MaterialSymmetry;
    /// # use pyrucast::models::elasticity::law::ElasticLaw;
    /// # use pyrucast::models::continuum::Law;
    /// # use pyrucast::aggregate::Aggregate;
    /// # use pyrucast::atoms::{ElementType, Node};
    /// # use pyrucast::containers::finite_element_space::FiniteElementSpace;
    /// # use pyrucast::containers::mesh::{Mesh, SubMesh};
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # use pyrucast::models::continuum::Continuum;
    /// # use pyrucast::models::tensor::Kinematics;
    /// # let coords = Handle::new(Coords::new(2).unwrap());
    /// # let n: Vec<Node> = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]
    /// #     .iter().map(|p| Node::create_in(coords.clone(), p).unwrap()).collect();
    /// # let mut sm = SubMesh::new(coords.clone(), ElementType::TRI3);
    /// # sm.add_cell(&[n[0].id(), n[1].id(), n[2].id()])?;
    /// # let fes = FiniteElementSpace::lagrange1(&Mesh::from_submesh(sm))?;
    /// # let c = Continuum::new(fes.get(0)?, Kinematics::PlaneStress, StrainMeasure::Linear, MaterialSymmetry::Isotropic, Law::Elastic(ElasticLaw::Linear))?;
    /// assert_eq!(c.space_dim(), 2);
    /// # Ok::<(), pyrucast::PyrucastError>(())
    /// ```
    #[inline]
    pub fn space_dim(&self) -> usize {
        match self.kinematics {
            Kinematics::PlaneStress | Kinematics::PlaneStrain | Kinematics::Axisymmetric => 2,
            Kinematics::Full3D => 3,
        }
    }

    /// The kinematic hypothesis strains are measured under.
    ///
    /// ```
    /// # use pyrucast::ops::element_field::StrainMeasure;
    /// # use pyrucast::models::symmetry::MaterialSymmetry;
    /// # use pyrucast::models::elasticity::law::ElasticLaw;
    /// # use pyrucast::models::continuum::Law;
    /// # use pyrucast::aggregate::Aggregate;
    /// # use pyrucast::atoms::{ElementType, Node};
    /// # use pyrucast::containers::finite_element_space::FiniteElementSpace;
    /// # use pyrucast::containers::mesh::{Mesh, SubMesh};
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # use pyrucast::models::continuum::Continuum;
    /// # use pyrucast::models::tensor::Kinematics;
    /// # let coords = Handle::new(Coords::new(2).unwrap());
    /// # let n: Vec<Node> = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]
    /// #     .iter().map(|p| Node::create_in(coords.clone(), p).unwrap()).collect();
    /// # let mut sm = SubMesh::new(coords.clone(), ElementType::TRI3);
    /// # sm.add_cell(&[n[0].id(), n[1].id(), n[2].id()])?;
    /// # let fes = FiniteElementSpace::lagrange1(&Mesh::from_submesh(sm))?;
    /// # let c = Continuum::new(fes.get(0)?, Kinematics::PlaneStress, StrainMeasure::Linear, MaterialSymmetry::Isotropic, Law::Elastic(ElasticLaw::Linear))?;
    /// assert_eq!(c.kinematics(), Kinematics::PlaneStress);
    /// # Ok::<(), pyrucast::PyrucastError>(())
    /// ```
    #[inline]
    pub fn kinematics(&self) -> Kinematics {
        self.kinematics
    }

    /// The symmetry of the elastic constants.
    ///
    /// ```
    /// # use pyrucast::ops::element_field::StrainMeasure;
    /// # use pyrucast::models::symmetry::MaterialSymmetry;
    /// # use pyrucast::models::elasticity::law::ElasticLaw;
    /// # use pyrucast::models::continuum::Law;
    /// # use pyrucast::aggregate::Aggregate;
    /// # use pyrucast::atoms::{ElementType, Node};
    /// # use pyrucast::containers::finite_element_space::FiniteElementSpace;
    /// # use pyrucast::containers::mesh::{Mesh, SubMesh};
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # use pyrucast::models::continuum::Continuum;
    /// # use pyrucast::models::tensor::Kinematics;
    /// # let coords = Handle::new(Coords::new(2).unwrap());
    /// # let n: Vec<Node> = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]
    /// #     .iter().map(|p| Node::create_in(coords.clone(), p).unwrap()).collect();
    /// # let mut sm = SubMesh::new(coords.clone(), ElementType::TRI3);
    /// # sm.add_cell(&[n[0].id(), n[1].id(), n[2].id()])?;
    /// # let fes = FiniteElementSpace::lagrange1(&Mesh::from_submesh(sm))?;
    /// let c = Continuum::new(fes.get(0)?, Kinematics::PlaneStress, StrainMeasure::Linear, MaterialSymmetry::Orthotropic, Law::Elastic(ElasticLaw::Linear))?;
    /// assert_eq!(c.symmetry(), MaterialSymmetry::Orthotropic);
    /// # Ok::<(), pyrucast::PyrucastError>(())
    /// ```
    #[inline]
    pub fn symmetry(&self) -> MaterialSymmetry {
        self.symmetry
    }

    /// The strain components a law of this modelling reads, in Voigt order,
    /// under the name of its measure (`eps`, `E` or `H`) — every component,
    /// row by row, of the deformation gradient `F`.
    ///
    /// ```
    /// # use pyrucast::ops::element_field::StrainMeasure;
    /// # use pyrucast::models::symmetry::MaterialSymmetry;
    /// # use pyrucast::models::elasticity::law::ElasticLaw;
    /// # use pyrucast::models::continuum::Law;
    /// # use pyrucast::aggregate::Aggregate;
    /// # use pyrucast::atoms::{ElementType, Node};
    /// # use pyrucast::containers::finite_element_space::FiniteElementSpace;
    /// # use pyrucast::containers::mesh::{Mesh, SubMesh};
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # use pyrucast::models::continuum::Continuum;
    /// # use pyrucast::models::tensor::Kinematics;
    /// # let coords = Handle::new(Coords::new(2).unwrap());
    /// # let n: Vec<Node> = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]
    /// #     .iter().map(|p| Node::create_in(coords.clone(), p).unwrap()).collect();
    /// # let mut sm = SubMesh::new(coords.clone(), ElementType::TRI3);
    /// # sm.add_cell(&[n[0].id(), n[1].id(), n[2].id()])?;
    /// # let fes = FiniteElementSpace::lagrange1(&Mesh::from_submesh(sm))?;
    /// # let c = Continuum::new(fes.get(0)?, Kinematics::PlaneStress, StrainMeasure::Linear, MaterialSymmetry::Isotropic, Law::Elastic(ElasticLaw::Linear))?;
    /// // Four components in 2-D: the out-of-plane `zz` joins the plane ones
    /// // (the hoop on a body of revolution).
    /// assert_eq!(c.strain_reads(), ["eps_xx", "eps_yy", "eps_zz", "eps_xy"]);
    /// # Ok::<(), pyrucast::PyrucastError>(())
    /// ```
    pub fn strain_reads(&self) -> Vec<String> {
        if self.measure == StrainMeasure::Gradient {
            full_tensor_names("F", self.space_dim())
        } else {
            voigt::strain_reads(self.measure.prefix(), self.space_dim())
        }
    }

    /// The stress components a law of this modelling writes, in Voigt order,
    /// under the name of the dual of its measure (`sigma`, `S` or `T`) — every
    /// component, row by row, of the nominal stress `P`, the dual of `F`.
    ///
    /// ```
    /// # use pyrucast::ops::element_field::StrainMeasure;
    /// # use pyrucast::models::symmetry::MaterialSymmetry;
    /// # use pyrucast::models::elasticity::law::ElasticLaw;
    /// # use pyrucast::models::continuum::Law;
    /// # use pyrucast::aggregate::Aggregate;
    /// # use pyrucast::atoms::{ElementType, Node};
    /// # use pyrucast::containers::finite_element_space::FiniteElementSpace;
    /// # use pyrucast::containers::mesh::{Mesh, SubMesh};
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # use pyrucast::models::continuum::Continuum;
    /// # use pyrucast::models::tensor::Kinematics;
    /// # let coords = Handle::new(Coords::new(2).unwrap());
    /// # let n: Vec<Node> = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]
    /// #     .iter().map(|p| Node::create_in(coords.clone(), p).unwrap()).collect();
    /// # let mut sm = SubMesh::new(coords.clone(), ElementType::TRI3);
    /// # sm.add_cell(&[n[0].id(), n[1].id(), n[2].id()])?;
    /// # let fes = FiniteElementSpace::lagrange1(&Mesh::from_submesh(sm))?;
    /// # let c = Continuum::new(fes.get(0)?, Kinematics::PlaneStress, StrainMeasure::Linear, MaterialSymmetry::Isotropic, Law::Elastic(ElasticLaw::Linear))?;
    /// assert_eq!(c.stress_names(), ["sigma_xx", "sigma_yy", "sigma_zz", "sigma_xy"]);
    /// # Ok::<(), pyrucast::PyrucastError>(())
    /// ```
    pub fn stress_names(&self) -> Vec<String> {
        // Cauchy for small strains, second Piola–Kirchhoff for Green–Lagrange,
        // `T` for Hencky, the first Piola–Kirchhoff for `F`; `new` admits no
        // other measure.
        let prefix = match self.measure {
            StrainMeasure::Gradient => return full_tensor_names("P", self.space_dim()),
            StrainMeasure::GreenLagrange => "S",
            StrainMeasure::Hencky => "T",
            _ => "sigma",
        };
        voigt_names(prefix, self.space_dim())
    }

    /// Element kernel: local stiffness `K_e = Σ_g (Bᵀ D B) |J| w` of one cell,
    /// written into `ke` (flat row-major, side `space_dim·n_nodes`, **node-major
    /// / component-minor** dof order `dof = node·space_dim + component`). Pure
    /// and sequential — driven in parallel by
    /// [`crate::models::kernel::assemble_block`]. Law-independent: it is the
    /// iteration operator of every law, the elastic stiffness.
    ///
    /// `D` is built at **every** Gauss point from that point's material: a
    /// material field may vary inside a cell — moduli depending on the
    /// temperature at the point, a heterogeneous `E(x)` — and the stiffness
    /// integrates what the field holds, as the law does on the residual side.
    ///
    /// ```
    /// # use pyrucast::ops::element_field::StrainMeasure;
    /// # use pyrucast::models::elasticity::law::ElasticLaw;
    /// # use pyrucast::models::continuum::Law;
    /// # use pyrucast::models::tensor::Kinematics;
    /// # use pyrucast::aggregate::Aggregate;
    /// # use pyrucast::atoms::{ElementType, Node};
    /// # use pyrucast::containers::element_field::SubElementField;
    /// # use pyrucast::containers::field::SubField;
    /// # use pyrucast::containers::finite_element_space::FiniteElementSpace;
    /// # use pyrucast::containers::matrix::{DofOrdering, Symmetry};
    /// # use pyrucast::containers::mesh::{Mesh, SubMesh};
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # use pyrucast::models::continuum::Continuum;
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
    /// # let vars = || (vec!["f_x".to_string(), "f_y".to_string()],
    /// #                vec!["u_x".to_string(), "u_y".to_string()]);
    /// # let mat = Handle::new(SubElementField::from_uniform_per_component(
    /// #     zone.clone(), vec!["E".into(), "nu".into()], &[210_000.0, 0.3])?);
    /// # use pyrucast::models::ElementLayout;
    /// let c = Continuum::new(zone.clone(), Kinematics::PlaneStress, StrainMeasure::Linear, MaterialSymmetry::Isotropic, Law::Elastic(ElasticLaw::Linear))?;
    /// // The element kernel, as the driver calls it. The stiffness matrix of
    /// // a free solid is **singular**: its rows sum to zero, a rigid-body
    /// // motion generating no force.
    /// //
    /// // `E` then `nu`: the field is stored in the contract's order, so the
    /// // table is the identity. A real assembly would have it resolved by
    /// // `SubModel::element_layout`, which accepts any order.
    /// let lay = ElementLayout { material: vec![0, 1], optional_material: vec![], state: vec![] };
    /// let (duals, primals) = vars();
    /// let block = assemble_block(
    ///     std::slice::from_ref(&zone), &support, &support, duals, primals,
    ///     DofOrdering::NodesThenVars, Symmetry::Full, &mat, None,
    ///     |cells, m, _s, ke| c.element_stiffness(&cells[0], m, &lay, ke),
    /// )?;
    /// let total: f64 = block.iter_entries()?.into_iter().map(|(_, _, _, _, v)| v).sum();
    /// assert!(total.abs() < 1e-6);
    /// # Ok::<(), pyrucast::PyrucastError>(())
    /// ```
    pub fn element_stiffness(
        &self,
        cell: &KernelCell,
        material: &SubElementField,
        lay: &ElementLayout,
        ke: &mut [f64],
    ) -> Result<()> {
        let geom = &cell.geom;
        // The same `Bᵀ D B` loop as the tangent, `D` being the elastic one of
        // the point — read **by index**: the zone resolved the names once.
        self.element_tangent_with(
            cell,
            |g, d| {
                let row = material.row(geom.cell, g);
                match &self.law {
                    Law::Elastic(law) => law.elastic(self, &lay.material, row, d),
                    Law::Plastic(law) => law.elastic(self, &lay.material, row, d),
                    Law::Damage(law) => law.elastic(self, &lay.material, row, d),
                    Law::MFront(law) => law.elastic(self, &lay.material, row, d),
                }
            },
            ke,
        )
    }

    /// Element kernel: local **consistent mass** `M_e = Σ_g ρ (Nᵀ N) |J| w` of
    /// one cell, written into `ke` (same flat row-major, **node-major /
    /// component-minor** dof order as [`element_stiffness`](Self::element_stiffness)).
    /// The vector shape-function matrix is block-diagonal, so
    /// `M[(i,a),(j,b)] = δ_ab ρ ∫ N_i N_j`. Density `ρ` is read from the optional
    /// material component `rho`, at every Gauss point. Pure, sequential and
    /// law-independent.
    ///
    /// ```
    /// # use pyrucast::ops::element_field::StrainMeasure;
    /// # use pyrucast::models::symmetry::MaterialSymmetry;
    /// # use pyrucast::models::elasticity::law::ElasticLaw;
    /// # use pyrucast::models::continuum::Law;
    /// # use pyrucast::aggregate::Aggregate;
    /// # use pyrucast::atoms::{ElementType, Node};
    /// # use pyrucast::containers::element_field::SubElementField;
    /// # use pyrucast::containers::field::SubField;
    /// # use pyrucast::containers::finite_element_space::FiniteElementSpace;
    /// # use pyrucast::containers::matrix::{DofOrdering, Symmetry};
    /// # use pyrucast::containers::mesh::{Mesh, SubMesh};
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # use pyrucast::models::continuum::Continuum;
    /// # use pyrucast::models::kernel::assemble_block;
    /// # use pyrucast::models::tensor::Kinematics;
    /// # let coords = Handle::new(Coords::new(2).unwrap());
    /// # let n: Vec<Node> = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]
    /// #     .iter().map(|p| Node::create_in(coords.clone(), p).unwrap()).collect();
    /// # let mut sm = SubMesh::new(coords.clone(), ElementType::TRI3);
    /// # sm.add_cell(&[n[0].id(), n[1].id(), n[2].id()]).unwrap();
    /// # let fes = FiniteElementSpace::lagrange1(&Mesh::from_submesh(sm)).unwrap();
    /// # let zone = fes.get(0).unwrap();
    /// # let support = pyrucast::containers::mesh::SubMesh::to_poi1(&zone.read().submesh());
    /// # let vars = || (vec!["f_x".to_string(), "f_y".to_string()],
    /// #                vec!["u_x".to_string(), "u_y".to_string()]);
    /// # let mat = Handle::new(SubElementField::from_uniform_per_component(
    /// #     zone.clone(), vec!["rho".into()], &[2.0])?);
    /// # use pyrucast::models::ElementLayout;
    /// # use pyrucast::containers::field::ABSENT_COMPONENT;
    /// # let c = Continuum::new(zone.clone(), Kinematics::PlaneStress, StrainMeasure::Linear, MaterialSymmetry::Isotropic, Law::Elastic(ElasticLaw::Linear))?;
    /// // Mass reads only `rho`, the first **optional** component of the
    /// // continuum's contract (`["rho", "alpha"]`): `alpha` is absent here.
    /// let lay = ElementLayout {
    ///     material: vec![],
    ///     optional_material: vec![0, ABSENT_COMPONENT],
    ///     state: vec![],
    /// };
    /// // The total mass is found in the sum of the entries, once per
    /// // direction: ρ × area × space_dim.
    /// let (duals, primals) = vars();
    /// let block = assemble_block(
    ///     std::slice::from_ref(&zone), &support, &support, duals, primals,
    ///     DofOrdering::NodesThenVars, Symmetry::Full, &mat, None,
    ///     |cells, m, _s, ke| c.element_mass(&cells[0], m, &lay, ke),
    /// )?;
    /// let total: f64 = block.iter_entries()?.into_iter().map(|(_, _, _, _, v)| v).sum();
    /// assert!((total - 2.0 * 0.5 * 2.0).abs() < 1e-9);
    /// # Ok::<(), pyrucast::PyrucastError>(())
    /// ```
    pub fn element_mass(
        &self,
        cell: &KernelCell,
        material: &SubElementField,
        lay: &ElementLayout,
        ke: &mut [f64],
    ) -> Result<()> {
        let geom = &cell.geom;
        let n_nodes = geom.n_nodes;
        let space_dim = geom.space_dim;
        let dofs = space_dim * n_nodes;
        // `rho` is the first optional component of every continuum law:
        // absent, there is no mass to integrate.
        let i_rho = lay.optional_material[RHO_SLOT];
        if i_rho == ABSENT_COMPONENT {
            return Err(PyrucastError::Message(
                "Continuum mass matrix: material component `rho` (density) is required".into(),
            ));
        }
        // `∫ ρ Nᵢ Nⱼ`, the same scalar block on every component's diagonal.
        let mut block = [0.0_f64; MAX_CELL_NODES * MAX_CELL_NODES];
        let block = &mut block[..n_nodes * n_nodes];
        value_matrix(cell, |g| material.row(geom.cell, g)[i_rho as usize], block);
        for i in 0..n_nodes {
            for j in 0..n_nodes {
                for a in 0..space_dim {
                    ke[(i * space_dim + a) * dofs + j * space_dim + a] += block[i * n_nodes + j];
                }
            }
        }
        Ok(())
    }

    /// Element kernel: local **geometric (initial-stress) stiffness**
    ///   `Kg[(i,a),(j,b)] = δ_ab Σ_g Σ_cd (∂N_i/∂x_c) σ_cd (∂N_j/∂x_e) |J| w`
    /// of one cell, written into `ke` (same flat, node-major / component-minor
    /// dof order as [`element_stiffness`](Self::element_stiffness)). The scalar
    /// `∇N_i·σ·∇N_j` is applied to each displacement component's diagonal block
    /// (`δ_ab`). The current Cauchy stress `σ` (Voigt-named) is read from
    /// `state` per Gauss point. Pure, sequential and law-independent.
    ///
    /// ```
    /// # use pyrucast::ops::element_field::StrainMeasure;
    /// # use pyrucast::models::symmetry::MaterialSymmetry;
    /// # use pyrucast::models::elasticity::law::ElasticLaw;
    /// # use pyrucast::models::continuum::Law;
    /// # use pyrucast::aggregate::Aggregate;
    /// # use pyrucast::atoms::{ElementType, Node};
    /// # use pyrucast::containers::element_field::SubElementField;
    /// # use pyrucast::containers::field::SubField;
    /// # use pyrucast::containers::finite_element_space::FiniteElementSpace;
    /// # use pyrucast::containers::matrix::{DofOrdering, Symmetry};
    /// # use pyrucast::containers::mesh::{Mesh, SubMesh};
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # use pyrucast::models::continuum::Continuum;
    /// # use pyrucast::models::kernel::assemble_block;
    /// # use pyrucast::models::tensor::Kinematics;
    /// # let coords = Handle::new(Coords::new(2).unwrap());
    /// # let n: Vec<Node> = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]
    /// #     .iter().map(|p| Node::create_in(coords.clone(), p).unwrap()).collect();
    /// # let mut sm = SubMesh::new(coords.clone(), ElementType::TRI3);
    /// # sm.add_cell(&[n[0].id(), n[1].id(), n[2].id()]).unwrap();
    /// # let fes = FiniteElementSpace::lagrange1(&Mesh::from_submesh(sm)).unwrap();
    /// # let zone = fes.get(0).unwrap();
    /// # let support = pyrucast::containers::mesh::SubMesh::to_poi1(&zone.read().submesh());
    /// # let vars = || (vec!["f_x".to_string(), "f_y".to_string()],
    /// #                vec!["u_x".to_string(), "u_y".to_string()]);
    /// # let stress = Handle::new(SubElementField::from_uniform_per_component(
    /// #     zone.clone(),
    /// #     vec!["sigma_xx".into(), "sigma_yy".into(), "sigma_xy".into()],
    /// #     &[100.0, 0.0, 0.0])?);
    /// # // The geometric stiffness reads no material; the assembler wants one,
    /// # // so it is given a useless one rather than an Option.
    /// # let dummy = Handle::new(SubElementField::from_uniform_per_component(
    /// #     zone.clone(), vec!["E".into(), "nu".into()], &[210_000.0, 0.3])?);
    /// # use pyrucast::models::ElementLayout;
    /// # let c = Continuum::new(zone.clone(), Kinematics::PlaneStress, StrainMeasure::Linear, MaterialSymmetry::Isotropic, Law::Elastic(ElasticLaw::Linear))?;
    /// // The convention reads `[σ_xx, σ_xy, σ_yy]`; the field above is stored
    /// // as `[σ_xx, σ_yy, σ_xy]`. That is all the table absorbs.
    /// let lay = ElementLayout {
    ///     material: vec![],
    ///     optional_material: vec![],
    ///     state: vec![0, 2, 1],
    /// };
    /// // The **geometric** stiffness, the one of buckling: it comes from the
    /// // stress state, not from the material. Under tension it is positive
    /// // definite; its sign is what decides the critical load.
    /// let (duals, primals) = vars();
    /// let block = assemble_block(
    ///     std::slice::from_ref(&zone), &support, &support, duals, primals,
    ///     DofOrdering::NodesThenVars, Symmetry::Full, &dummy, Some(&stress),
    ///     |cells, _m, s, ke| c.element_geometric(&cells[0], s.unwrap(), &lay, ke),
    /// )?;
    /// // It too is singular: the rigid modes cost nothing in it.
    /// let total: f64 = block.iter_entries()?.into_iter().map(|(_, _, _, _, v)| v).sum();
    /// assert!(total.abs() < 1e-9);
    /// # Ok::<(), pyrucast::PyrucastError>(())
    /// ```
    pub fn element_geometric(
        &self,
        cell: &KernelCell,
        stress: &SubElementField,
        lay: &ElementLayout,
        ke: &mut [f64],
    ) -> Result<()> {
        let geom = &cell.geom;
        let n_nodes = geom.n_nodes;
        let d = geom.space_dim;
        let dofs = d * n_nodes;
        // `lay.state` is the Voigt stress in `voigt_matrix_reads` order, closed
        // by the hoop `σ_θθ` on a body of revolution — resolved once for the zone.
        let lay = &lay.state;
        // `gᵢⱼ = ∫ ∇Nᵢᵀ σ ∇Nⱼ`, the same scalar block on every component's
        // diagonal (δ_ab).
        let mut block = [0.0_f64; MAX_CELL_NODES * MAX_CELL_NODES];
        let block = &mut block[..n_nodes * n_nodes];
        gradient_matrix(
            cell,
            |g| {
                let mut sig = [0.0_f64; 9]; // [c * d + e]
                internal_force::voigt_stress_matrix(stress.row(geom.cell, g), lay, d, &mut sig);
                Ok(GradientCoefficient::Tensor(Matrix3::from_fn(|c, e| {
                    if c < d && e < d {
                        sig[c * d + e]
                    } else {
                        0.0
                    }
                })))
            },
            block,
        )?;
        for i in 0..n_nodes {
            for j in 0..n_nodes {
                for a in 0..d {
                    ke[(i * d + a) * dofs + (j * d + a)] += block[i * n_nodes + j];
                }
            }
        }
        // On a body of revolution the hoop strain's own non-linear part,
        // ½(u_r/r)², contributes `∫ σ_θθ Nᵢ Nⱼ / r²` on the radial diagonal —
        // the initial-stress counterpart of the `Nᵢ / r` row of `B`. The hoop
        // closes the read list, exactly as it does for `Bᵀσ`.
        if geom.axisymmetric {
            block.fill(0.0);
            let hoop = lay[lay.len() - 1] as usize;
            value_matrix(
                cell,
                |g| {
                    let r = geom.radius(g);
                    stress.row(geom.cell, g)[hoop] / (r * r)
                },
                block,
            );
            for i in 0..n_nodes {
                for j in 0..n_nodes {
                    ke[(i * d) * dofs + (j * d)] += block[i * n_nodes + j];
                }
            }
        }
        Ok(())
    }

    /// The consistent tangent of one cell, `∫ Bᵀ D B`, where `D` is the
    /// [`tangent_point`](BehaviorSubModel::tangent_point) of this continuum's
    /// law at each Gauss point — a direct call, since the type is known.
    ///
    /// ```
    /// # use pyrucast::models::symmetry::MaterialSymmetry;
    /// # use pyrucast::ops::element_field::StrainMeasure;
    /// # use pyrucast::aggregate::Aggregate;
    /// # use pyrucast::atoms::{ElementType, Node};
    /// # use pyrucast::containers::element_field::ElementField;
    /// # use pyrucast::containers::finite_element_space::FiniteElementSpace;
    /// # use pyrucast::containers::mesh::{Mesh, SubMesh};
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # use pyrucast::models::tensor::Kinematics;
    /// # use pyrucast::ops::{element_field, matrix, model};
    /// # let coords = Handle::new(Coords::new(2).unwrap());
    /// # let n: Vec<Node> = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]
    /// #     .iter().map(|p| Node::create_in(coords.clone(), p).unwrap()).collect();
    /// # let mut mesh = Mesh::from_submesh(SubMesh::new(coords, ElementType::QUA4));
    /// # mesh.add_cell(&[n[0].id(), n[1].id(), n[2].id(), n[3].id()])?;
    /// # let fes = FiniteElementSpace::lagrange1(&mesh)?;
    /// # let model = model::elasticity(&fes, Kinematics::PlaneStress, MaterialSymmetry::Isotropic, StrainMeasure::Linear)?;
    /// # let materials = element_field::material_field(
    /// #     &model, &[("E", 210_000.0), ("nu", 0.3)])?;
    /// # let eps = ElementField::new(
    /// #     &fes, vec!["eps_xx".into(), "eps_yy".into(), "eps_zz".into(), "eps_xy".into()])?;
    /// // End to end: the tangent of a linear law **is** its stiffness, and it
    /// // reaches it by the common path — without any field of moduli having
    /// // been materialised to carry it there.
    /// # let rest = element_field::behavior::initial_state(&model, &materials)?;
    /// let kt = matrix::tangent(&model, &rest, &eps, &materials, None)?;
    /// let k = matrix::stiffness(&model, &materials)?;
    /// assert_eq!(kt.to_dmatrix()?, k.to_dmatrix()?);
    /// # Ok::<(), pyrucast::PyrucastError>(())
    /// ```
    #[allow(clippy::too_many_arguments)]
    pub fn element_tangent(
        &self,
        cells: &[KernelCell],
        lay: &ZoneLayout,
        start: &SubElementField,
        end: &SubElementField,
        material: &SubElementField,
        dt: f64,
        ke: &mut [f64],
    ) -> Result<()> {
        let cell = &cells[0];
        let geom = &cell.geom;
        self.element_tangent_with(
            cell,
            |g, d| {
                self.tangent_point(
                    geom,
                    g,
                    lay,
                    start.row(geom.cell, g),
                    end.row(geom.cell, g),
                    material.row(geom.cell, g),
                    dt,
                    d,
                )
            },
            ke,
        )
    }

    pub(crate) fn element_tangent_with<F>(
        &self,
        cell: &KernelCell,
        mut d_at: F,
        ke: &mut [f64],
    ) -> Result<()>
    where
        F: FnMut(usize, &mut [[f64; 6]; 6]) -> Result<()>,
    {
        let geom = &cell.geom;
        let n_nodes = geom.n_nodes;
        let space_dim = geom.space_dim;
        let dofs = space_dim * n_nodes;
        let v = voigt_size(space_dim);
        // Same stack buffers as `element_stiffness`, outside the loop.
        let mut dn_buf = [0.0_f64; MAX_CELL_DOFS];
        let mut b: VoigtRows = [[0.0; MAX_CELL_DOFS]; 6];
        let mut db: VoigtRows = [[0.0; MAX_CELL_DOFS]; 6];
        let mut d = [[0.0_f64; 6]; 6];
        for g in 0..geom.n_gauss {
            // Same hoop row as `element_stiffness` on a body of revolution.
            let hoop = if self.kinematics.is_axisymmetric() {
                Some((cell.field.n(g), geom.radius(g)))
            } else {
                None
            };
            cell.dn_dx(g, &mut dn_buf[..n_nodes * space_dim])?;
            b_matrix_into(
                &dn_buf[..n_nodes * space_dim],
                n_nodes,
                space_dim,
                hoop,
                &mut b,
            );
            // The provider writes `D` into the caller's buffer. It is
            // **generic**, never a `&dyn Fn`: one virtual call per Gauss point
            // shows, and this kernel makes one per point.
            d_at(g, &mut d)?;
            // DB = D·B (voigt × dofs), then Kᵉ += Bᵀ (DB) · |J| w.
            for r in 0..v {
                for c in 0..dofs {
                    let mut acc = 0.0;
                    for w in 0..v {
                        acc += d[r][w] * b[w][c];
                    }
                    db[r][c] = acc;
                }
            }
            let w = geom.det_j_w(g);
            for r in 0..dofs {
                for c in 0..dofs {
                    let mut acc = 0.0;
                    for vv in 0..v {
                        acc += b[vv][r] * db[vv][c];
                    }
                    ke[r * dofs + c] += acc * w;
                }
            }
        }
        Ok(())
    }
}

/// The law at the Gauss point of a [`Continuum`], by family. Each family's
/// module answers, for its laws, what only the law knows: its material
/// contract, the state it writes and reads, its point kernels.
///
/// ```
/// # use pyrucast::models::continuum::Law;
/// # use pyrucast::models::damage::law::DamageLaw;
/// # use pyrucast::models::elasticity::law::ElasticLaw;
/// # use pyrucast::models::plasticity::law::PlasticLaw;
/// // One enum for every family: the continuum around it is the same.
/// let laws = [
///     Law::Elastic(ElasticLaw::Linear),
///     Law::Plastic(PlasticLaw::Isotropic),
///     Law::Damage(DamageLaw::Mazars),
/// ];
/// assert!(matches!(laws[1], Law::Plastic(_)));
/// ```
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Law {
    /// Elasticity.
    Elastic(ElasticLaw),
    /// Plasticity and viscoplasticity.
    Plastic(PlasticLaw),
    /// Damage.
    Damage(DamageLaw),
    /// A law compiled by MFront.
    MFront(MFrontLaw),
}

impl Law {
    /// The family's answers, for the questions asked once per zone. At the
    /// Gauss point, [`Continuum`] matches on the variant instead, so that the
    /// call is direct.
    pub(crate) fn as_kind(&self) -> &dyn LawKind {
        match self {
            Self::Elastic(law) => law,
            Self::Plastic(law) => law,
            Self::Damage(law) => law,
            Self::MFront(law) => law,
        }
    }
}

/// The components of an unsymmetric tensor of this modelling, row by row, then
/// the out-of-plane `zz` in 2-D: the layout
/// [`deformation`](fn@crate::ops::element_field::deformation) gives `F`.
fn full_tensor_names(prefix: &str, space_dim: usize) -> Vec<String> {
    let mut names = internal_force::full_matrix_reads(prefix, space_dim);
    if space_dim == 2 {
        names.push(format!("{prefix}_zz"));
    }
    names
}

/// What a family of laws answers to the continuum. Each method receives the
/// continuum `c`, which gives the kinematics, the measure, the symmetry and
/// the dimension: the law reads there what it needs.
pub(crate) trait LawKind: Sync {
    /// The family's name, which is the sub-model's label (`"Elasticity"`, …).
    fn label(&self) -> &'static str;

    /// The strain measures the law reads. Default: the three strains a
    /// small-strain law is read on.
    fn measures(&self) -> &'static [StrainMeasure] {
        &[
            StrainMeasure::Linear,
            StrainMeasure::GreenLagrange,
            StrainMeasure::Hencky,
        ]
    }

    /// The symmetries of the elastic constants this family reads. Default:
    /// the isotropic one.
    fn symmetries(&self) -> &'static [MaterialSymmetry] {
        &[MaterialSymmetry::Isotropic]
    }

    /// The material components the law requires.
    fn material_components(&self, c: &Continuum) -> Vec<String>;

    /// The material components the law accepts without requiring them: `rho`
    /// first, which the mass matrix reads by its rank ([`RHO_SLOT`]), then
    /// `alpha` if [`thermal_strain`](fn@crate::ops::element_field::thermal_strain)
    /// is to write the dilation of this law. Default: that pair.
    fn optional_material_components(&self) -> &'static [&'static str] {
        OPTIONAL_COMPONENTS
    }

    /// Whether the required material opens on the elastic constants of the
    /// symmetry (`E`, `nu`, …) — what gives the continuum an
    /// [`elastic_operator`](BehaviorSubModel::elastic_operator). Default:
    /// `true`.
    fn has_elastic_constants(&self) -> bool {
        true
    }

    /// What the law writes after the stresses. Default: nothing.
    fn state_names(&self, _c: &Continuum) -> Vec<String> {
        Vec::new()
    }

    /// What the law reads in the state at the start of the step. Default:
    /// nothing.
    fn state_reads(&self, _c: &Continuum) -> Vec<String> {
        Vec::new()
    }

    /// Seed the rest state where it is not zero. Default: nothing to seed.
    fn fill_initial_state(
        &self,
        _state: &mut SubElementField,
        _material: &SubElementField,
    ) -> Result<()> {
        Ok(())
    }

    /// Whether the law needs the time increment. Default: `false`.
    fn requires_dt(&self) -> bool {
        false
    }

    /// Where the law's consistent tangent comes from. Default: a closed form.
    fn tangent_source(&self) -> TangentSource {
        TangentSource::Analytic
    }

    /// Whether the law has a consistent tangent. Default: `false`.
    fn has_tangent(&self) -> bool {
        false
    }

    /// Whether the consistent tangent is symmetric, as the block is then
    /// declared. Default: `true`.
    fn symmetric_tangent(&self) -> bool {
        true
    }

    /// What the one-line summary writes after the kinematics. Default:
    /// nothing.
    fn detail(&self, _c: &Continuum) -> String {
        String::new()
    }

    /// The elastic modulus `D` at one Gauss point, written into `d` — the
    /// stiffness is `∫ Bᵀ D B`. `material` is the row of the point, `idx` the
    /// positions of the required components in it. Default: the elastic
    /// constants of the symmetry.
    #[inline]
    fn elastic(
        &self,
        c: &Continuum,
        idx: &[u32],
        material: &[f64],
        d: &mut [[f64; 6]; 6],
    ) -> Result<()> {
        symmetry::elastic_constitutive_into(
            material,
            idx,
            c.symmetry(),
            c.kinematics(),
            c.space_dim(),
            d,
        )?;
        Ok(())
    }

    /// The law at one Gauss point: the state at the end of the step, written
    /// into `out` — the stresses, then the [`state_names`](Self::state_names).
    #[allow(clippy::too_many_arguments)]
    fn integrate(
        &self,
        c: &Continuum,
        lay: &ZoneLayout,
        start: &[f64],
        end: &[f64],
        material: &[f64],
        dt: f64,
        out: &mut [f64],
    ) -> Result<()>;

    /// The consistent tangent at one Gauss point, in full 3-D, written into
    /// `d`. Default: an error, for a law without one.
    #[allow(clippy::too_many_arguments)]
    fn tangent(
        &self,
        _c: &Continuum,
        _lay: &ZoneLayout,
        _start: &[f64],
        _end: &[f64],
        _material: &[f64],
        _dt: f64,
        _d: &mut [[f64; 6]; 6],
    ) -> Result<()> {
        Err(PyrucastError::Message(format!(
            "{}: this law has no consistent tangent",
            self.label()
        )))
    }
}

impl SubModelKind for Continuum {
    fn label(&self) -> &'static str {
        self.law.as_kind().label()
    }

    fn fespace(&self) -> Option<&Handle<SubFiniteElementSpace>> {
        Some(&self.fespace)
    }

    fn primal_vars(&self) -> Vec<String> {
        (0..self.space_dim()).map(primal_name).collect()
    }

    fn dual_vars(&self) -> Vec<String> {
        (0..self.space_dim()).map(dual_name).collect()
    }

    fn physics(&self) -> &'static [Physics] {
        &[Physics::Mechanical]
    }

    fn as_behavior(&self) -> Option<&dyn BehaviorRules> {
        Some(self)
    }

    /// The kinematics, then what the law adds (a symmetry, a damage law).
    fn detail(&self) -> String {
        format!("{:?}{}", self.kinematics, self.law.as_kind().detail(self))
    }

    fn material_components(&self) -> Vec<String> {
        self.law.as_kind().material_components(self)
    }

    fn optional_material_components(&self) -> &'static [&'static str] {
        self.law.as_kind().optional_material_components()
    }

    /// The geometric stiffness reads the current stress; the tangent reads
    /// nothing, being evaluated at the point.
    /// What a continuum-mechanics **matrix** kernel reads from the state field,
    /// by [`MatrixKind`].
    ///
    /// ```
    /// # use pyrucast::ops::element_field::StrainMeasure;
    /// # use pyrucast::models::symmetry::MaterialSymmetry;
    /// # use pyrucast::models::elasticity::law::ElasticLaw;
    /// # use pyrucast::models::continuum::Law;
    /// # use pyrucast::aggregate::Aggregate;
    /// # use pyrucast::atoms::{ElementType, Node};
    /// # use pyrucast::containers::finite_element_space::FiniteElementSpace;
    /// # use pyrucast::containers::mesh::{Mesh, SubMesh};
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # use pyrucast::models::continuum::Continuum;
    /// # use pyrucast::models::tensor::Kinematics;
    /// # use pyrucast::models::{MatrixKind, SubModelKind};
    /// # let coords = Handle::new(Coords::new(2).unwrap());
    /// # let n: Vec<Node> = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]
    /// #     .iter().map(|p| Node::create_in(coords.clone(), p).unwrap()).collect();
    /// # let mut sm = SubMesh::new(coords.clone(), ElementType::TRI3);
    /// # sm.add_cell(&[n[0].id(), n[1].id(), n[2].id()])?;
    /// # let fes = FiniteElementSpace::lagrange1(&Mesh::from_submesh(sm))?;
    /// let c = Continuum::new(fes.get(0)?, Kinematics::PlaneStress, StrainMeasure::Linear, MaterialSymmetry::Isotropic, Law::Elastic(ElasticLaw::Linear))?;
    /// // A stiffness reads no state; the geometric stiffness reads the stress.
    /// assert!(c.element_state_reads(MatrixKind::Stiffness).is_empty());
    /// assert_eq!(c.element_state_reads(MatrixKind::Geometric),
    ///            ["sigma_xx", "sigma_xy", "sigma_yy"]);
    /// // Nor does the tangent: it is evaluated at the point, not re-read.
    /// assert!(c.element_state_reads(MatrixKind::Tangent).is_empty());
    /// # Ok::<(), pyrucast::PyrucastError>(())
    /// ```
    fn element_state_reads(&self, kind: MatrixKind) -> Vec<String> {
        match kind {
            // The current Cauchy stress, Voigt-named, closed by the hoop `σ_θθ`
            // on a body of revolution — the same list `Bᵀσ` reads.
            MatrixKind::Geometric => {
                let mut names = internal_force::voigt_matrix_reads("sigma", self.space_dim());
                if self.kinematics.is_axisymmetric() {
                    names.push("sigma_zz".to_string());
                }
                names
            }
            // A stiffness, a mass and — since the tangent is evaluated at the
            // point rather than re-read from a field — a tangent read nothing
            // but the material.
            MatrixKind::Stiffness | MatrixKind::Mass | MatrixKind::Tangent => Vec::new(),
        }
    }

    fn matrices(&self) -> &'static [MatrixKind] {
        use MatrixKind::{Geometric, Mass, Stiffness, Tangent};
        if self.law.as_kind().has_tangent() {
            &[Stiffness, Mass, Geometric, Tangent]
        } else {
            &[Stiffness, Mass, Geometric]
        }
    }

    fn layout(&self, kind: MatrixKind, galerkin: MatrixLayout) -> MatrixLayout {
        if kind == MatrixKind::Tangent && !self.law.as_kind().symmetric_tangent() {
            MatrixLayout {
                symmetry: Symmetry::None,
                ..galerkin
            }
        } else {
            galerkin
        }
    }

    fn element_matrix(
        &self,
        kind: MatrixKind,
        cells: &[KernelCell],
        material: &SubElementField,
        lay: &ElementLayout,
        inputs: &KernelState,
        ke: &mut [f64],
    ) -> Result<()> {
        match (kind, inputs) {
            (MatrixKind::Stiffness, _) => self.element_stiffness(&cells[0], material, lay, ke),
            (MatrixKind::Mass, _) => self.element_mass(&cells[0], material, lay, ke),
            (MatrixKind::Geometric, KernelState::State(stress)) => {
                self.element_geometric(&cells[0], stress, lay, ke)
            }
            (
                MatrixKind::Tangent,
                KernelState::Behavior {
                    lay: zone,
                    start,
                    end,
                    dt,
                },
            ) => self.element_tangent(cells, zone, start, end, material, *dt, ke),
            (kind, _) => Err(no_kernel(self.label(), kind)),
        }
    }

    /// `∫ Bᵀ σ` reads the Voigt stresses — or, for a large-transformation
    /// measure, the nominal stress `P` in full — closed by the hoop component
    /// on a body of revolution.
    fn internal_force_reads(&self) -> Vec<String> {
        let space_dim = self.space_dim();
        let (mut names, prefix) = if self.measure == StrainMeasure::Linear {
            (
                internal_force::voigt_matrix_reads("sigma", space_dim),
                "sigma",
            )
        } else {
            (internal_force::full_matrix_reads("P", space_dim), "P")
        };
        if self.kinematics.is_axisymmetric() {
            names.push(format!("{prefix}_zz"));
        }
        names
    }

    fn internal_force_element(
        &self,
        cells: &[KernelCell],
        stress: &SubElementField,
        lay: &[u32],
        _material: &SubElementField,
        _mat: &[u32],
        fe: &mut [f64],
    ) -> Result<()> {
        if self.measure == StrainMeasure::Linear {
            internal_force::continuum_internal_force_element(cells, stress, lay, fe)
        } else {
            internal_force::continuum_internal_force_element_full(cells, stress, lay, fe)
        }
    }
}

impl BehaviorSubModel for Continuum {
    fn strain_operator(&self) -> StrainOperator {
        StrainOperator::Deformation(self.measure)
    }

    fn deformation_reads(&self) -> Vec<String> {
        self.strain_reads()
    }

    /// The stresses, then what the law writes after them.
    fn behavior_output_components(&self) -> Vec<String> {
        let mut names = self.stress_names();
        names.extend(self.law.as_kind().state_names(self));
        names
    }

    fn state_reads(&self) -> Vec<String> {
        self.law.as_kind().state_reads(self)
    }

    /// The zero state, which the law seeds where its rest state is not zero.
    fn initial_state(&self, material: &SubElementField) -> Result<SubElementField> {
        let mut state =
            SubElementField::new(self.fespace.clone(), self.behavior_output_components())?;
        self.law
            .as_kind()
            .fill_initial_state(&mut state, material)?;
        Ok(state)
    }

    fn requires_dt(&self) -> bool {
        self.law.as_kind().requires_dt()
    }

    fn tangent_source(&self) -> TangentSource {
        self.law.as_kind().tangent_source()
    }

    fn continuum(&self) -> Option<&Continuum> {
        Some(self)
    }

    /// The elastic part of the law, of the continuum's symmetry.
    fn elastic_operator(&self) -> Option<&Continuum> {
        self.law.as_kind().has_elastic_constants().then_some(self)
    }

    /// A `match` on the family, at each Gauss point: each branch is a direct
    /// call, which the compiler may inline, and every point of a zone takes
    /// the same one.
    // `#[inline]`, as on `tangent_point`: the compiler does not inline four
    // branches by itself, and each point of every law would pay one more call.
    #[inline]
    fn integrate_point(
        &self,
        _geom: &CellGeom,
        _g: usize,
        lay: &ZoneLayout,
        start: &[f64],
        end: &[f64],
        material: &[f64],
        dt: f64,
        out: &mut [f64],
    ) -> Result<()> {
        match &self.law {
            Law::Elastic(law) => law.integrate(self, lay, start, end, material, dt, out),
            Law::Plastic(law) => law.integrate(self, lay, start, end, material, dt, out),
            Law::Damage(law) => law.integrate(self, lay, start, end, material, dt, out),
            Law::MFront(law) => law.integrate(self, lay, start, end, material, dt, out),
        }
    }

    #[inline]
    fn tangent_point(
        &self,
        _geom: &CellGeom,
        _g: usize,
        lay: &ZoneLayout,
        start: &[f64],
        end: &[f64],
        material: &[f64],
        dt: f64,
        d: &mut [[f64; 6]; 6],
    ) -> Result<()> {
        match &self.law {
            Law::Elastic(law) => law.tangent(self, lay, start, end, material, dt, d),
            Law::Plastic(law) => law.tangent(self, lay, start, end, material, dt, d),
            Law::Damage(law) => law.tangent(self, lay, start, end, material, dt, d),
            Law::MFront(law) => law.tangent(self, lay, start, end, material, dt, d),
        }
    }
}
