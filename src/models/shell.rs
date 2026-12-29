//! Shells — the physics, for any shell formulation.
//!
//! A shell is a **surface** carrying membrane forces *and* bending moments. Its
//! elements are manifolds (`ref_dim = 2` in a 3-D space), which is exactly the
//! case the continuum guard of [`crate::models::elasticity`] rejects: a solid
//! kernel would build `B` from the tangential gradient and be rank-deficient
//! through the thickness. A shell has its own kernel, and its own kinematics.
//!
//! As everywhere else in this crate, the **formulation is an attribute**
//! ([`ShellFormulation`]) rather than a physics of its own: the DOFs, the local frame,
//! the membrane law and the rotation to the global axes are shared, and only the
//! bending/shear treatment differs.
//!
//! | formulation | transverse shear | elements | when |
//! |---|---|---|---|
//! | `thick` (Reissner-Mindlin) | yes, reduced-integrated | TRI3, QUA4 | the general case |
//! | `kirchhoff` (DKT/DKQ) | imposed zero at discrete points | TRI3, QUA4 | thin shells, no locking by construction |
//!
//! ## Six DOFs per node, and the drilling one
//!
//! The natural kinematics of a shell is five degrees of freedom — three
//! translations and two rotations of the normal fibre. But the fifth and sixth
//! are only distinguishable in the **local** frame, and a global assembler
//! numbers DOFs by name. So the element carries six, `u_x…u_z, r_x…r_z`, exactly
//! like [`frame3d`](crate::models::frame3d) — which also lets a shell and a
//! space frame share nodes with no adaptor at all.
//!
//! The sixth, the rotation about the normal, is the **drilling** DOF, and a flat
//! facet has no physical stiffness against it: left alone it makes the element
//! matrix singular. It is tied instead to the membrane's own in-plane rotation,
//!
//! ```text
//! ω_z = ½(∂v/∂x − ∂u/∂y),      K_drill = α·G·h·∫ (θ_z − ω_z)² dA
//! ```
//!
//! which is a physically meaningful statement (the drilling rotation should
//! follow the material's) rather than a numerical prop. A plain diagonal penalty
//! would be the tempting shortcut and would be **wrong**: it resists a rigid
//! rotation of the whole facet about its normal, which costs no energy.
//!
//! ## The local frame is per element
//!
//! Nodal DOFs are global, so the rotation from local to global axes must be one
//! matrix per **element**, not per Gauss point. It is built from the node
//! coordinates — the first edge, and the facet normal — which makes it exact for
//! a flat facet and a well-behaved average for a slightly warped one.
//!
//! ## Isotropic or orthotropic sections
//!
//! The material symmetry is an attribute too. An orthotropic section reads its
//! constants in the material axes and its fibre `V1` in the global ones; each
//! facet projects the fibre on its own plane and turns the plane-stress law to
//! its local axes ([`symmetry::shell_material_rotation`],
//! [`symmetry::orthotropic_shell_law`]). A cell's section is read once
//! (`Section`); an isotropic one reads `E, nu` into the isotropic laws.
//!
//! ## The mass is a thin shell's
//!
//! `ρ h ∫ N_i N_j` on the three translations, with the linear shape functions;
//! the rotations carry none, the rotary inertia of the fibre being left out.

pub mod kirchhoff;
pub mod thick;

use crate::atoms::ElementType;
use crate::containers::element_field::SubElementField;
use crate::containers::finite_element_space::{
    Interpolation, QuadratureRule, SubFiniteElementSpace,
};
use crate::containers::model::SubModel;
use crate::error::{PyrucastError, Result};
use crate::handle::Handle;
use crate::models::kernel::{
    add_variable_block, require_nodal_basis, value_matrix, MAX_CELL_DOFS, MAX_CELL_NODES,
};
use crate::models::owned_components;
use crate::models::symmetry::{self, MaterialSymmetry};
use crate::models::ElementLayout;
use crate::models::MatrixKind;
use crate::models::ZoneLayout;
use crate::models::{
    BehaviorRules, BehaviorSubModel, CellGeom, KernelCell, MatrixLayout, Physics, StrainOperator,
    SubModelKind,
};
use serde::{Deserialize, Serialize};

/// Primal DOF names — three translations and three rotations, as for a space
/// frame, so the two share nodes directly.
const PRIMAL: [&str; 6] = ["u_x", "u_y", "u_z", "r_x", "r_y", "r_z"];
/// Dual DOF names (force and moment).
const DUAL: [&str; 6] = ["f_x", "f_y", "f_z", "m_x", "m_y", "m_z"];
/// The thickness, by name, in every contract.
const THICKNESS: &str = "h";
/// Required material of an isotropic shell: the elastic constants and the
/// thickness.
const MATERIAL_COMPONENTS: &[&str] = &["E", "nu", THICKNESS];

/// Where the thickness sits in the material contract
/// ([`SubModelKind::material_components`]): after the elastic constants, and before
/// the fibre in an orthotropic contract.
fn thickness_slot(symmetry: MaterialSymmetry, formulation: ShellFormulation) -> usize {
    match symmetry {
        MaterialSymmetry::Isotropic => MATERIAL_COMPONENTS.len() - 1,
        _ if formulation.has_transverse_shear() => {
            symmetry::ORTHOTROPIC_SHELL.len() + symmetry::ORTHOTROPIC_SHELL_SHEAR.len()
        }
        _ => symmetry::ORTHOTROPIC_SHELL.len(),
    }
}

/// The translations, first three of [`PRIMAL`] / [`DUAL`]: the only unknowns a
/// shell's mass reads.
const TRANSLATIONS: usize = 3;

/// A shell's maximum width: four nodes (QUA4) at six DOFs. `Shell::new` refuses
/// any element other than TRI3 or QUA4, so the bound is acquired at build time
/// — and all of a kernel's buffers fit on the **stack**.
pub(crate) const MAX_SHELL_DOFS: usize = 24;

/// A shell matrix, `MAX_SHELL_DOFS²` flat.
pub(crate) type ShellMatrix = [f64; MAX_SHELL_DOFS * MAX_SHELL_DOFS];
/// A shell's local derivatives at the nodes.
pub(crate) type ShellNodes2 = [[f64; 2]; 4];

/// A shell's generalised strain-displacement matrix, on the stack.
///
/// Rows are the generalised strains in the order [`Shell::deformation_reads`]
/// names them; columns are the facet's **local** degrees of freedom, six per
/// node (`6i + k`). Nine by twenty-four is a `QUA4`'s size, and a formulation
/// with no transverse shear fills the leading block.
pub(crate) type ShellB = [[f64; MAX_SHELL_DOFS]; SHELL_STRAINS];

/// Rows of a [`ShellB`]: three membrane, three bending, one drilling, two
/// transverse shear.
pub(crate) const SHELL_STRAINS: usize = 9;
/// Where each block of rows begins. The first seven are integrated at **full**
/// quadrature and the last two at the **reduced** point, which is why the
/// drilling row sits between the bending and the shear rather than last: the
/// order is the order of integration.
const MEMBRANE_ROW: usize = 0;
const BENDING_ROW: usize = 3;
const DRILL_ROW: usize = 6;
pub(crate) const SHEAR_ROW: usize = 7;
/// The generalised strains a shell carries, in the row order of its `B` —
/// paired **by position** with the forces below.
const STRAINS: [&str; SHELL_STRAINS] = [
    "eps_xx", "eps_yy", "eps_xy", "kappa_xx", "kappa_yy", "kappa_xy", "drill", "gamma_xz",
    "gamma_yz",
];

/// The generalised forces a shell behaviour reports: membrane, bending, the
/// **drilling** moment, and — where the formulation has one — transverse shear.
///
/// `M_drill` is conjugate to the drilling residual `θ_z − ω_z`, and it is an
/// internal force like any other: the constraint does work, so a residual that
/// omitted it would not equal `K·u`. It was missing only because nothing had
/// ever asked a shell for its internal forces.
const BEHAVIOR: [&str; SHELL_STRAINS] = [
    "N_xx", "N_yy", "N_xy", "M_xx", "M_yy", "M_xy", "M_drill", "Q_xz", "Q_yz",
];
/// The seven a formulation without transverse shear reports: `BEHAVIOR` cut
/// short at the rows the reduced quadrature would have carried.
const BEHAVIOR_NO_SHEAR: usize = SHEAR_ROW;

/// Which shell formulation a [`Shell`] uses.
///
/// ```
/// # use pyrucast::models::shell::{self, ShellFormulation};
/// // Reissner-Mindlin carries transverse shear as a DOF of its own; discrete
/// // Kirchhoff cancels it at chosen points, which makes the thin limit exact
/// // and removes any locking.
/// assert!(ShellFormulation::Thick.has_transverse_shear());
/// assert!(!ShellFormulation::Kirchhoff.has_transverse_shear());
/// ```
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum ShellFormulation {
    /// Reissner-Mindlin: the transverse shear is a degree of freedom of its own,
    /// integrated **reduced** against locking. The general case.
    #[default]
    Thick,
    /// Discrete Kirchhoff (DKT on TRI3, DKQ on QUA4): the transverse shear is
    /// **imposed zero** at discrete points rather than integrated, so the thin
    /// limit is exact by construction and there is nothing left to lock.
    ///
    /// > New variants go at the **end** — `bincode` serialises the index.
    Kirchhoff,
}

impl ShellFormulation {
    /// The lowercase name (the inverse of
    /// [`from_name`](crate::named::Named::from_name)).
    ///
    /// ```
    /// # use pyrucast::models::shell::{self, ShellFormulation};
    /// assert_eq!(ShellFormulation::Thick.name(), "thick");
    /// # use pyrucast::named::Named;
    /// assert_eq!(ShellFormulation::from_name(ShellFormulation::Thick.name()), Some(ShellFormulation::Thick));
    /// ```
    pub fn name(self) -> &'static str {
        match self {
            Self::Thick => "thick",
            Self::Kirchhoff => "kirchhoff",
        }
    }

    /// Whether the formulation carries a transverse shear at all. A discrete
    /// Kirchhoff element does not: it has no shear strain, no shear subspace and
    /// no shear force to report.
    ///
    /// ```
    /// # use pyrucast::models::shell::{self, ShellFormulation};
    /// // This is what decides whether a **second**, reduced quadrature is
    /// // needed to integrate the shear without locking.
    /// assert!(ShellFormulation::Thick.has_transverse_shear());
    /// assert!(!ShellFormulation::Kirchhoff.has_transverse_shear());
    /// ```
    pub fn has_transverse_shear(self) -> bool {
        matches!(self, Self::Thick)
    }
}

impl crate::named::Named for ShellFormulation {
    const LABEL: &'static str = "shell formulation";
    const VALUES: &'static [Self] = &[Self::Thick, Self::Kirchhoff];

    fn name(self) -> &'static str {
        ShellFormulation::name(self)
    }
}

impl ShellFormulation {
    /// The **generalised strains** this formulation carries, in the row order of
    /// its `B` — and therefore in the order its section forces are conjugate to.
    ///
    /// The first seven are integrated at full quadrature (membrane, bending,
    /// drilling); the last two, the transverse shear, at the reduced point. A
    /// formulation without one simply stops after the seventh.
    ///
    /// ```
    /// # use pyrucast::models::shell::{self, ShellFormulation};
    /// assert_eq!(ShellFormulation::Thick.strains().len(), 9);
    /// // Discrete Kirchhoff has no transverse shear: its list stops where the
    /// // reduced quadrature begins.
    /// assert_eq!(ShellFormulation::Kirchhoff.strains().len(), 7);
    /// assert_eq!(ShellFormulation::Kirchhoff.strains()[6], "drill");
    /// ```
    pub fn strains(self) -> &'static [&'static str] {
        &STRAINS[..if self.has_transverse_shear() {
            SHELL_STRAINS
        } else {
            SHEAR_ROW
        }]
    }
}

impl std::fmt::Display for ShellFormulation {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}

/// Shell physics on a **surface** FE subspace in 3-D.
///
/// ```
/// # use pyrucast::aggregate::Aggregate;
/// # use pyrucast::atoms::{ElementType, Interpolation, Node};
/// # use pyrucast::containers::finite_element_space::FiniteElementSpace;
/// # use pyrucast::containers::mesh::{Mesh, SubMesh};
/// # use pyrucast::coords::Coords;
/// # use pyrucast::handle::Handle;
/// # use pyrucast::models::SubModelKind;
/// # let coords = Handle::new(Coords::new(3).unwrap());
/// # let n: Vec<Node> = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]
/// #     .iter().map(|p| Node::create_in(coords.clone(), p).unwrap()).collect();
/// # let mut sm = SubMesh::new(coords.clone(), ElementType::TRI3);
/// # sm.add_cell(&n.iter().map(|x| x.id()).collect::<Vec<_>>()).unwrap();
/// # let mesh = Mesh::from_submesh(sm);
/// # let fes = FiniteElementSpace::lagrange1(&mesh).unwrap();
/// # let zone = fes.get(0).unwrap();
/// # use pyrucast::models::shell::{Shell, ShellFormulation};
/// # use pyrucast::models::symmetry::MaterialSymmetry;
/// // A shell lives on a surface embedded in 3-D and carries the thickness in
/// // its material.
/// let s = Shell::new(zone.clone(), ShellFormulation::Thick, MaterialSymmetry::Isotropic)?;
/// assert!(s.material_components().contains(&"h".to_string()));
/// # Ok::<(), pyrucast::PyrucastError>(())
/// ```
#[derive(Clone, Serialize, Deserialize)]
pub struct Shell {
    /// Full-quadrature subspace — membrane and bending.
    pub(crate) fespace: Handle<SubFiniteElementSpace>,
    /// Reduced-quadrature subspace over the **same** submesh — the transverse
    /// shear, whose full integration is what locks a thin shell. `None` for a
    /// formulation that has no transverse shear to integrate.
    pub(crate) shear: Option<Handle<SubFiniteElementSpace>>,
    pub(crate) formulation: ShellFormulation,
    /// The material the section reads: isotropic, or orthotropic about a fibre
    /// projected on each facet.
    pub(crate) symmetry: MaterialSymmetry,
}

/// The FE subspace of a shell: a **manifold** of TRI3 or QUA4 in a 3-D
/// configuration. It is settled here, once for the zone and as early as
/// possible — by the physics at construction, by an operator on entry — and
/// nothing below asks again: the shell kernels' arrays stop at four nodes, and
/// the local frame reads the normal of the facet.
pub(crate) fn require_shell_space(
    fespace: &Handle<SubFiniteElementSpace>,
    who: &str,
) -> Result<()> {
    let (space_dim, ref_dim, element) = {
        let s = fespace.read();
        (
            s.space_dim(),
            s.ref_dim(),
            s.submesh().read().element_type(),
        )
    };
    if !matches!(element, ElementType::TRI3 | ElementType::QUA4) {
        return Err(PyrucastError::Message(format!(
            "{who}: expected TRI3 or QUA4, got {element:?}"
        )));
    }
    if space_dim != 3 || ref_dim != 2 {
        return Err(PyrucastError::Message(format!(
            "{who}: a shell is a surface in space — expected a 2-D element in a 3-D \
             configuration, got a {ref_dim}-D element in {space_dim}-D"
        )));
    }
    Ok(())
}

impl Shell {
    /// Shell physics on a surface FE subspace. Errors unless the subspace is a
    /// **manifold** of TRI3 or QUA4 in a 3-D configuration, and for an
    /// anisotropic `symmetry`: a section is isotropic or orthotropic.
    ///
    /// ```
    /// # use pyrucast::aggregate::Aggregate;
    /// # use pyrucast::atoms::{ElementType, Interpolation, Node};
    /// # use pyrucast::containers::finite_element_space::FiniteElementSpace;
    /// # use pyrucast::containers::mesh::{Mesh, SubMesh};
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # use pyrucast::models::SubModelKind;
    /// # let coords = Handle::new(Coords::new(3).unwrap());
    /// # let n: Vec<Node> = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]
    /// #     .iter().map(|p| Node::create_in(coords.clone(), p).unwrap()).collect();
    /// # let mut sm = SubMesh::new(coords.clone(), ElementType::TRI3);
    /// # sm.add_cell(&n.iter().map(|x| x.id()).collect::<Vec<_>>()).unwrap();
    /// # let mesh = Mesh::from_submesh(sm);
    /// # let fes = FiniteElementSpace::lagrange1(&mesh).unwrap();
    /// # let zone = fes.get(0).unwrap();
    /// # use pyrucast::models::shell::{Shell, ShellFormulation};
    /// # use pyrucast::models::symmetry::MaterialSymmetry;
    /// // A shell lives on a surface embedded in 3-D and carries the thickness
    /// // in its material.
    /// let s = Shell::new(zone.clone(), ShellFormulation::Thick, MaterialSymmetry::Isotropic)?;
    /// assert!(s.material_components().contains(&"h".to_string()));
    /// // Orthotropic: the in-plane constants, the transverse shear moduli of a
    /// // thick section, the thickness and the fibre.
    /// let wood =
    ///     Shell::new(zone.clone(), ShellFormulation::Thick, MaterialSymmetry::Orthotropic)?;
    /// assert_eq!(
    ///     wood.material_components(),
    ///     ["E_1", "E_2", "nu_12", "G_12", "G_13", "G_23", "h", "V1X", "V1Y", "V1Z"]
    /// );
    /// // No section is anisotropic.
    /// assert!(Shell::new(zone, ShellFormulation::Thick, MaterialSymmetry::Anisotropic).is_err());
    /// # Ok::<(), pyrucast::PyrucastError>(())
    /// ```
    pub fn new(
        fespace: Handle<SubFiniteElementSpace>,
        formulation: ShellFormulation,
        symmetry: MaterialSymmetry,
    ) -> Result<Self> {
        if symmetry == MaterialSymmetry::Anisotropic {
            return Err(PyrucastError::Message(
                "Shell: a section is isotropic or orthotropic — an anisotropic one is not \
                 supported"
                    .into(),
            ));
        }
        let submesh = fespace.read().submesh();
        require_shell_space(&fespace, "Shell")?;
        require_nodal_basis(&fespace, "Shell")?;
        // The shear subspace shares the mesh and differs only by quadrature. It
        // is built here rather than asked for: nothing about it is the caller's
        // to choose, and `element_stiffness` reads the two `CellGeom` as **one**
        // cell — an invariant worth establishing by construction rather than
        // validating. A discrete Kirchhoff element has no shear term at all, so
        // it declares none: a second subspace would be an integration the
        // formulation never does.
        let shear = formulation
            .has_transverse_shear()
            .then(|| {
                SubFiniteElementSpace::new(
                    submesh,
                    Interpolation::Lagrange1,
                    QuadratureRule::Reduced,
                )
                .map(Handle::new)
            })
            .transpose()?;
        Ok(Self {
            fespace,
            shear,
            formulation,
            symmetry,
        })
    }
}

impl SubModelKind for Shell {
    fn primal_vars(&self) -> Vec<String> {
        PRIMAL.iter().map(|s| s.to_string()).collect()
    }

    fn dual_vars(&self) -> Vec<String> {
        DUAL.iter().map(|s| s.to_string()).collect()
    }

    fn as_behavior(&self) -> Option<&dyn BehaviorRules> {
        Some(self)
    }

    /// Internal forces `f = ∫ Bᵀ σ dA` — the **transpose** of the `B` this
    /// physics builds its stiffness from (`b_into`, `shear_b_into`),
    /// integrated against the generalised forces. The continuum default reads a
    /// Voigt stress tensor, which a field carrying `N`, `M` and `Q` has never
    /// had.
    ///
    /// The read list is the behaviour's own output, in its own order, so the
    /// `k`-th force is conjugate to the `k`-th row of `B`.
    fn internal_force_reads(&self) -> Vec<String> {
        BehaviorSubModel::behavior_output_components(self)
    }

    /// The two quadratures again, on the other side of the same `B`: membrane,
    /// bending and drilling at the full Gauss points, the transverse shear at
    /// the **reduced** one — the point its stiffness integrates it at, and
    /// therefore the only point at which `∫ Bᵀσ` can equal `K·u`.
    ///
    /// The shear force is element-constant, a shell-deformation operator having
    /// sampled its strain at that same reduced point, so which full Gauss row it
    /// is read from does not matter.
    fn internal_force_element(
        &self,
        cells: &[KernelCell],
        stress: &SubElementField,
        lay: &[usize],
        _material: &SubElementField,
        _mat: &[usize],
        fe: &mut [f64],
    ) -> Result<()> {
        let full = &cells[0];
        let geom = &full.geom;
        let (n, cell) = (geom.n_nodes, geom.cell);
        let side = 6 * n;
        let frame = local_frame(geom)?;
        let setup = bending_setup(self.formulation, geom, &frame)?;
        // The forces accumulate in the **local** frame, the one `B` is written
        // in; the rotation to the global axes comes at the end, once.
        let mut b: ShellB = [[0.0; MAX_SHELL_DOFS]; SHELL_STRAINS];
        let mut local = [0.0_f64; MAX_SHELL_DOFS];
        for g in 0..geom.n_gauss {
            let w = b_into(full, &frame, &setup, g, &mut b)?;
            let row = stress.row(cell, g);
            for (k, brow) in b[..SHEAR_ROW].iter().enumerate() {
                let s = row[lay[k]] * w;
                for i in 0..side {
                    local[i] += brow[i] * s;
                }
            }
        }
        if let Some(reduced) = cells.get(1) {
            let row = stress.row(cell, 0);
            for g in 0..reduced.geom.n_gauss {
                let w = shear_b_into(reduced, &frame, g, &mut b)?;
                for (k, brow) in b[SHEAR_ROW..].iter().enumerate() {
                    let s = row[lay[SHEAR_ROW + k]] * w;
                    for i in 0..side {
                        local[i] += brow[i] * s;
                    }
                }
            }
        }
        // `Tᵀ f_loc`: the transpose of the rotation the DOFs underwent, triplet
        // by triplet — translations then rotations of each node.
        for blk in 0..(side / 3) {
            let o = blk * 3;
            for i in 0..3 {
                fe[o + i] += (0..3).map(|k| frame[k][i] * local[o + k]).sum::<f64>();
            }
        }
        Ok(())
    }

    /// A linear section law: the consistent tangent **is** the elastic stiffness.
    fn tangent_is_stiffness(&self) -> bool {
        true
    }

    fn physics(&self) -> &'static [Physics] {
        &[Physics::Mechanical]
    }

    fn label(&self) -> &'static str {
        "Shell"
    }

    /// The formulation and the symmetry of the elastic constants.
    fn detail(&self) -> String {
        format!("{}, {}", self.formulation, self.symmetry)
    }

    fn fespace(&self) -> Option<&Handle<SubFiniteElementSpace>> {
        Some(&self.fespace)
    }

    /// The subspace of the transverse shear is built again on the new zone.
    fn laid_on(&self, fespace: Handle<SubFiniteElementSpace>) -> Option<SubModel> {
        let shell = Self::new(fespace, self.formulation, self.symmetry)
            .expect("a section that holds on a zone holds on part of its cells");
        Some(SubModel::Shell(shell))
    }

    /// `E, nu, h` for an isotropic section; for an orthotropic one, the
    /// in-plane constants, the transverse shear moduli where the formulation
    /// has a shear, the thickness, then the fibre `V1X, V1Y, V1Z` — the order
    /// the kernels read them in.
    fn material_components(&self) -> Vec<String> {
        if self.symmetry == MaterialSymmetry::Isotropic {
            return owned_components(MATERIAL_COMPONENTS);
        }
        let mut contract = owned_components(&symmetry::ORTHOTROPIC_SHELL);
        if self.formulation.has_transverse_shear() {
            contract.extend(owned_components(&symmetry::ORTHOTROPIC_SHELL_SHEAR));
        }
        contract.push(THICKNESS.to_string());
        contract.extend(owned_components(&symmetry::SHELL_FRAME));
        contract
    }

    /// `rho` for a mass matrix, `k_s` to override the shear-correction factor
    /// (`5/6` by default, the value for a homogeneous rectangular section) —
    /// the latter only where there is a shear to correct.
    fn optional_material_components(&self) -> &'static [&'static str] {
        match self.formulation {
            ShellFormulation::Thick => &["rho", "k_s"],
            ShellFormulation::Kirchhoff => &["rho"],
        }
    }

    fn mass_components(&self) -> Vec<String> {
        owned_components(&["rho", THICKNESS])
    }

    fn matrices(&self) -> &'static [MatrixKind] {
        &[MatrixKind::Stiffness, MatrixKind::Mass]
    }

    /// The stiffness integrates the shear on its own subspace, after the
    /// membrane-bending one; the mass carries the three translations alone.
    fn layout(&self, kind: MatrixKind, galerkin: MatrixLayout) -> MatrixLayout {
        match kind {
            MatrixKind::Stiffness => {
                let mut fespaces = galerkin.fespaces;
                fespaces.extend(self.shear.clone());
                MatrixLayout {
                    fespaces,
                    ..galerkin
                }
            }
            MatrixKind::Mass => MatrixLayout {
                dual_vars: owned_components(&DUAL[..TRANSLATIONS]),
                primal_vars: owned_components(&PRIMAL[..TRANSLATIONS]),
                ..galerkin
            },
            _ => galerkin,
        }
    }

    fn element_stiffness(
        &self,
        cells: &[KernelCell],
        material: &SubElementField,
        lay: &ElementLayout,
        ke: &mut [f64],
    ) -> Result<()> {
        match self.formulation {
            ShellFormulation::Thick => {
                thick::element_stiffness(&cells[0], &cells[1], material, lay, self.symmetry, ke)
            }
            ShellFormulation::Kirchhoff => {
                kirchhoff::element_stiffness(&cells[0], material, lay, self.symmetry, ke)
            }
        }
    }

    /// `M[(i,a),(j,a)] = Σ_g ρ h N_i N_j |J|_g w_g` on each translation `a`,
    /// node-major over `u_x, u_y, u_z` (the layout of
    /// the mass [`layout`](SubModelKind::layout)).
    fn element_mass(
        &self,
        cells: &[KernelCell],
        material: &SubElementField,
        lay: &ElementLayout,
        ke: &mut [f64],
    ) -> Result<()> {
        let cell = &cells[0];
        let geom = &cell.geom;
        let n_nodes = geom.n_nodes;
        let (rho, h) = (lay.material[0], lay.material[1]);
        // `∫ ρh Nᵢ Nⱼ`, the same scalar block on each translation's diagonal.
        let mut block = [0.0_f64; MAX_CELL_NODES * MAX_CELL_NODES];
        let block = &mut block[..n_nodes * n_nodes];
        value_matrix(
            cell,
            |g| {
                let row = material.row(geom.cell, g);
                row[rho] * row[h]
            },
            block,
        );
        for a in 0..TRANSLATIONS {
            add_variable_block(block, n_nodes, TRANSLATIONS, (a, a), ke);
        }
        Ok(())
    }
}

impl BehaviorSubModel for Shell {
    /// Membrane and bending always; the two shear forces only where the
    /// formulation has a shear strain to derive them from. A discrete Kirchhoff
    /// element does not: its `Q` is a **reaction**, recovered from the gradient
    /// of the moments, not a constitutive product — reporting it here would
    /// state a law that does not exist.
    fn behavior_output_components(&self) -> Vec<String> {
        let n = if self.formulation.has_transverse_shear() {
            BEHAVIOR.len()
        } else {
            BEHAVIOR_NO_SHEAR
        };
        BEHAVIOR[..n].iter().map(|s| s.to_string()).collect()
    }

    /// The generalised forces from the generalised strains — a linear law, as
    /// for every structural element: `N = D_m·ε`, `M = D_b·κ`, `Q = D_s·γ`.
    ///
    /// The strains come in as the components a shell-deformation operator would
    /// produce (`eps_xx`, `kappa_xx`, `gamma_xz`, …), all in the **local** frame.
    fn deformation_reads(&self) -> Vec<String> {
        owned_components(self.formulation.strains())
    }

    fn strain_operator(&self) -> StrainOperator {
        StrainOperator::Shell(self.formulation)
    }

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
        let section = Section::read(
            self.symmetry,
            self.formulation,
            material,
            &lay.material,
            geom,
        )?;
        let dm = section.membrane();
        let db = section.bending();
        let d = |k: usize| end[lay.deformation[k]];

        let eps = [d(0), d(1), d(2)];
        let kappa = [d(3), d(4), d(5)];
        for i in 0..3 {
            out[i] = (0..3).map(|j| dm[i][j] * eps[j]).sum();
            out[3 + i] = (0..3).map(|j| db[i][j] * kappa[j]).sum();
        }
        // The drilling moment: `α·G·h·(θ_z − ω_z)`, the law of a stress whose
        // strain is a single number.
        out[DRILL_ROW] = section.drilling() * d(DRILL_ROW);
        if self.formulation.has_transverse_shear() {
            let k_s = thick::shear_factor(material, &lay.optional_material);
            let gamma = [d(SHEAR_ROW), d(SHEAR_ROW + 1)];
            match section.shear(k_s) {
                ShearLaw::Isotropic(ds) => {
                    for i in 0..2 {
                        out[SHEAR_ROW + i] = ds * gamma[i];
                    }
                }
                ShearLaw::Oriented(ds) => {
                    for i in 0..2 {
                        out[SHEAR_ROW + i] = ds[i][0] * gamma[0] + ds[i][1] * gamma[1];
                    }
                }
            }
        }
        Ok(())
    }
}

// ─── The local frame ────────────────────────────────────────────────────────

/// The element's local triad `[e₁, e₂, n]`, each a unit vector in global
/// coordinates.
///
/// Built from the **node coordinates** — the first edge and the facet normal —
/// rather than from a Gauss point, because the nodal DOFs it rotates are one set
/// per element. Exact for a flat facet; for a slightly warped quadrilateral it is
/// the natural average, and warping beyond that is a meshing question.
///
/// ```
/// # use pyrucast::aggregate::Aggregate;
/// # use pyrucast::atoms::{ElementType, Node};
/// # use pyrucast::containers::element_field::SubElementField;
/// # use pyrucast::containers::finite_element_space::FiniteElementSpace;
/// # use pyrucast::containers::matrix::DofOrdering;
/// # use pyrucast::containers::mesh::{Mesh, SubMesh};
/// # use pyrucast::coords::Coords;
/// # use pyrucast::handle::Handle;
/// # use pyrucast::models::kernel::{assemble_block, reduce_cells};
/// # use pyrucast::models::shell;
/// # let coords = Handle::new(Coords::new(3).unwrap());
/// # let n: Vec<Node> = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]
/// #     .iter().map(|p| Node::create_in(coords.clone(), p).unwrap()).collect();
/// # let mut sm = SubMesh::new(coords.clone(), ElementType::TRI3);
/// # sm.add_cell(&[n[0].id(), n[1].id(), n[2].id()]).unwrap();
/// # let fes = FiniteElementSpace::lagrange1(&Mesh::from_submesh(sm)).unwrap();
/// # let zone = fes.get(0).unwrap();
/// # let support = pyrucast::containers::mesh::SubMesh::to_poi1(&zone.read().submesh());
/// # let mat = Handle::new(SubElementField::from_uniform_per_component(
/// #     zone.clone(), vec!["E".into(), "nu".into(), "h".into()],
/// #     &[210_000.0, 0.3, 0.01]).unwrap());
/// # let dof_names = || (vec!["f_x".to_string(), "f_y".to_string(), "f_z".to_string(),
/// #                    "m_x".to_string(), "m_y".to_string(), "m_z".to_string()],
/// #               vec!["u_x".to_string(), "u_y".to_string(), "u_z".to_string(),
/// #                    "r_x".to_string(), "r_y".to_string(), "r_z".to_string()]);
/// // An orthonormal triad `[e₁, e₂, n]`, built on the **nodes** — the first
/// // edge and the facet normal — not on a Gauss point: the DOFs it rotates
/// // are one set per element.
/// reduce_cells(&zone, |cell| {
///     let f = shell::local_frame(&cell.geom)?;
///     assert!((f[0][0] - 1.0).abs() < 1e-12); // e₁ follows the first edge
///     assert!((f[2][2] - 1.0).abs() < 1e-12); // n is the normal, here +z
///     let dot: f64 = (0..3).map(|k| f[0][k] * f[1][k]).sum();
///     assert!(dot.abs() < 1e-12);
///     Ok(0.0)
/// })?;
/// # Ok::<(), pyrucast::PyrucastError>(())
/// ```
pub fn local_frame(geom: &CellGeom) -> Result<[[f64; 3]; 3]> {
    // Three immutable borrows coexist: nothing to copy over.
    let (p0, p1, p2) = (geom.node_coord(0), geom.node_coord(1), geom.node_coord(2));
    let a: [f64; 3] = std::array::from_fn(|i| p1[i] - p0[i]);
    let b: [f64; 3] = std::array::from_fn(|i| p2[i] - p0[i]);
    let cross = [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ];
    let unit = |v: [f64; 3], what: &str| -> Result<[f64; 3]> {
        let n = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
        if n <= f64::EPSILON {
            return Err(PyrucastError::Message(format!(
                "Shell: cell {} is degenerate ({what} is null)",
                geom.cell
            )));
        }
        Ok([v[0] / n, v[1] / n, v[2] / n])
    };
    let e1 = unit(a, "the first edge")?;
    let n = unit(cross, "the normal")?;
    let e2 = [
        n[1] * e1[2] - n[2] * e1[1],
        n[2] * e1[0] - n[0] * e1[2],
        n[0] * e1[1] - n[1] * e1[0],
    ];
    Ok([e1, e2, n])
}

/// Shape-function derivatives with respect to the **local** in-plane axes at
/// Gauss point `g`, `[i][a]` for `a ∈ {0, 1}`. Returns the integration weight
/// `|J|·w_g`, which the derivatives' Jacobian already gave.
///
/// The tangential gradient [`KernelCell::dn_dx`] already lies in the tangent
/// plane, so projecting it on `e₁`, `e₂` is exactly the local derivative — no
/// inverse, no second Jacobian.
pub(crate) fn local_derivatives_into(
    cell: &KernelCell,
    frame: &[[f64; 3]; 3],
    g: usize,
    out: &mut ShellNodes2,
) -> Result<f64> {
    let geom = &cell.geom;
    let mut dn_buf = [0.0_f64; MAX_CELL_DOFS];
    let dn = &mut dn_buf[..geom.n_nodes * geom.space_dim];
    let w = cell.dn_dx(g, dn)?;
    for (i, o) in out[..geom.n_nodes].iter_mut().enumerate() {
        let grad = [dn[i * 3], dn[i * 3 + 1], dn[i * 3 + 2]];
        *o = [
            (0..3).map(|k| grad[k] * frame[0][k]).sum(),
            (0..3).map(|k| grad[k] * frame[1][k]).sum(),
        ];
    }
    Ok(w)
}

/// The node coordinates in the element's own plane, `[i] = (x, y)`.
///
/// The first node is the origin and the first edge the `x` axis, so a flat facet
/// is described exactly by two numbers per node. This is what a formulation
/// needs when its basis is written on the **geometry** rather than on the
/// reference element — a discrete-Kirchhoff element, whose side coefficients are
/// built from edge lengths and directions.
pub(crate) fn local_coords_into(geom: &CellGeom, frame: &[[f64; 3]; 3], out: &mut ShellNodes2) {
    let origin = geom.node_coord(0);
    for (i, o) in out[..geom.n_nodes].iter_mut().enumerate() {
        let p = geom.node_coord(i);
        let d: [f64; 3] = std::array::from_fn(|k| p[k] - origin[k]);
        *o = [
            (0..3).map(|k| d[k] * frame[0][k]).sum(),
            (0..3).map(|k| d[k] * frame[1][k]).sum(),
        ];
    }
}

/// Weight of the drilling constraint, relative to `G·h`.
///
/// Small enough not to stiffen the shell, large enough to remove the
/// singularity. The constraint it weights is physical (`θ_z` should follow the
/// membrane rotation), so the answer is insensitive to the exact value over
/// several decades — which is what one wants from a regularisation.
const DRILLING_WEIGHT: f64 = 1e-3;

/// The drilling modulus `α·G·h` — the "law" of a constraint whose strain is a
/// single number.
///
/// It sits beside [`thick::membrane_law`] and the rest because it is one of
/// them: a modulus, on the `D` side, with nothing of the geometry in it.
pub(crate) fn drilling_law(e: f64, nu: f64, h: f64) -> f64 {
    DRILLING_WEIGHT * e / (2.0 * (1.0 + nu)) * h
}

/// The transverse-shear law of a cell on `(γ_xz, γ_yz)`: one modulus
/// `k_s·G·h` for an isotropic section, a `2×2` matrix once a fibre orients it.
pub(crate) enum ShearLaw {
    Isotropic(f64),
    Oriented([[f64; 2]; 2]),
}

/// A cell's section, read **once** from one row of its material: the
/// constants its laws are built from, in the facet's local axes.
// `Isotropic` carries three numbers and `Orthotropic` a 6×6 law. Boxing would
// even the two out at the price of one heap allocation per cell, in kernels
// where everything else lives on the stack, as `BendingSetup` does.
#[allow(clippy::large_enum_variant)]
pub(crate) enum Section {
    /// The isotropic constants, read as they are: the laws come from
    /// [`thick::membrane_law`] and its siblings.
    Isotropic { e: f64, nu: f64, h: f64 },
    /// The orthotropic law turned to the facet's local axes
    /// ([`symmetry::orthotropic_shell_law`]); `g_12`, the in-plane shear
    /// modulus of the material axes, weights the drilling constraint.
    Orthotropic {
        law: [[f64; 6]; 6],
        g_12: f64,
        h: f64,
    },
}

impl Section {
    /// The section of the cell of `geom`, from the material `row` and the
    /// positions `slots` of the contract's components in it. An orthotropic
    /// section projects its fibre on the facet ([`local_frame`]); an isotropic
    /// one needs no frame and builds none.
    pub(crate) fn read(
        symmetry: MaterialSymmetry,
        formulation: ShellFormulation,
        row: &[f64],
        slots: &[usize],
        geom: &CellGeom,
    ) -> Result<Self> {
        let v = |k: usize| row[slots[k]];
        if symmetry == MaterialSymmetry::Isotropic {
            return Ok(Self::Isotropic {
                e: v(0),
                nu: v(1),
                h: v(2),
            });
        }
        // `E_1, E_2, nu_12, G_12`, then `G_13, G_23` where there is a shear,
        // then `h` and the fibre: the order of `material_components`.
        let (g_13, g_23) = if formulation.has_transverse_shear() {
            (v(4), v(5))
        } else {
            (0.0, 0.0)
        };
        let at = thickness_slot(symmetry, formulation);
        let frame = local_frame(geom)?;
        let rotation =
            symmetry::shell_material_rotation([v(at + 1), v(at + 2), v(at + 3)], &frame)?;
        let law =
            symmetry::orthotropic_shell_law([v(0), v(1)], v(2), [v(3), g_13, g_23], &rotation)?;
        Ok(Self::Orthotropic {
            law,
            g_12: v(3),
            h: v(at),
        })
    }

    /// `D_m`: the plane-stress law times the thickness.
    pub(crate) fn membrane(&self) -> [[f64; 3]; 3] {
        match *self {
            Self::Isotropic { e, nu, h } => thick::membrane_law(e, nu, h),
            Self::Orthotropic { ref law, h, .. } => {
                std::array::from_fn(|i| std::array::from_fn(|j| law[IN_PLANE[i]][IN_PLANE[j]] * h))
            }
        }
    }

    /// `D_b`: the plane-stress law times `h³/12`.
    pub(crate) fn bending(&self) -> [[f64; 3]; 3] {
        match *self {
            Self::Isotropic { e, nu, h } => thick::bending_law(e, nu, h),
            Self::Orthotropic { ref law, h, .. } => {
                let s = h * h * h / 12.0;
                std::array::from_fn(|i| std::array::from_fn(|j| law[IN_PLANE[i]][IN_PLANE[j]] * s))
            }
        }
    }

    /// The drilling modulus `α·G·h`, with `G_12` for an orthotropic section.
    pub(crate) fn drilling(&self) -> f64 {
        match *self {
            Self::Isotropic { e, nu, h } => drilling_law(e, nu, h),
            Self::Orthotropic { g_12, h, .. } => DRILLING_WEIGHT * g_12 * h,
        }
    }

    /// `D_s = k_s·h·G` on `(γ_xz, γ_yz)`.
    pub(crate) fn shear(&self, k_s: f64) -> ShearLaw {
        match *self {
            Self::Isotropic { e, nu, h } => ShearLaw::Isotropic(thick::shear_law(e, nu, h, k_s)),
            Self::Orthotropic { ref law, h, .. } => {
                // Voigt `xz` is slot 4, `yz` slot 3: the order of the shear rows.
                let s = k_s * h;
                ShearLaw::Oriented([
                    [s * law[4][4], s * law[4][3]],
                    [s * law[3][4], s * law[3][3]],
                ])
            }
        }
    }
}

/// The in-plane slots (`xx, yy, xy`) of a Voigt law: what a membrane or a
/// bending law reads of it.
const IN_PLANE: [usize; 3] = [0, 1, 5];

/// What a formulation settles **once per cell** before it can write a bending
/// row of `B`.
///
/// Nothing at all for [Reissner-Mindlin](thick), whose fibre rotation is an
/// interpolated field and whose curvature is therefore its plain gradient; the
/// mid-side elimination for [discrete Kirchhoff](kirchhoff), which is where that
/// formulation's whole content lives.
// `Direct` carries nothing and `Discrete` a kilobyte and a half of elimination.
// Boxing would even the two out, at the price of one heap allocation **per
// cell**, in a loop where everything else — the 24×24 element matrix included —
// lives on the stack. The waste is a stack offset; the cure would be a malloc.
#[allow(clippy::large_enum_variant)]
pub(crate) enum BendingSetup {
    /// The rotation is a field of its own: nothing to eliminate first.
    Direct,
    /// The discrete-Kirchhoff elimination, and the in-plane geometry it was
    /// built from.
    Discrete(kirchhoff::Setup),
}

/// The per-cell setup a formulation needs, settled from the geometry alone.
pub(crate) fn bending_setup(
    formulation: ShellFormulation,
    geom: &CellGeom,
    frame: &[[f64; 3]; 3],
) -> Result<BendingSetup> {
    Ok(match formulation {
        ShellFormulation::Thick => BendingSetup::Direct,
        ShellFormulation::Kirchhoff => BendingSetup::Discrete(kirchhoff::Setup::new(geom, frame)?),
    })
}

/// The cell's degrees of freedom in the element's **local** frame — the columns
/// `B` is written on.
///
/// `dofs` is a node-major gather of the six global components; `out` is the
/// `6n` local vector, each node's translation and rotation triple rotated by
/// the triad. The exact inverse of the `Tᵀ` an internal force comes back
/// through.
pub(crate) fn local_dofs(n_nodes: usize, frame: &[[f64; 3]; 3], dofs: &[f64], out: &mut [f64]) {
    for i in 0..n_nodes {
        for triple in 0..2 {
            let o = 6 * i + 3 * triple;
            for k in 0..3 {
                out[o + k] = (0..3).map(|c| frame[k][c] * dofs[o + c]).sum();
            }
        }
    }
}

/// The rows of `B` a facet integrates at **full** quadrature — membrane,
/// bending and drilling — in the element's local frame, at Gauss point `g`.
///
/// Every entry of the `7 × 6n` block is written, so a caller's buffer needs no
/// clearing between points. Returns the integration weight `|J|·w_g` at `g`.
///
/// This is the one place a shell says how its degrees of freedom become strains.
/// The stiffness integrates `Bᵀ D B` with it and the internal forces `Bᵀ σ`,
/// which is what keeps a residual and a tangent describing the same element —
/// and what the two formulations share, differing only in the bending rows.
pub(crate) fn b_into(
    cell: &KernelCell,
    frame: &[[f64; 3]; 3],
    setup: &BendingSetup,
    g: usize,
    b: &mut ShellB,
) -> Result<f64> {
    let geom = &cell.geom;
    let n = geom.n_nodes;
    let side = 6 * n;
    for row in b[..SHEAR_ROW].iter_mut() {
        row[..side].fill(0.0);
    }
    let mut dn: ShellNodes2 = [[0.0; 2]; 4];
    let w = local_derivatives_into(cell, frame, g, &mut dn)?;
    let shape = cell.field.n(g);
    for i in 0..n {
        let (dx, dy) = (dn[i][0], dn[i][1]);
        let (u, v, tz) = (6 * i, 6 * i + 1, 6 * i + 5);
        // Membrane `ε` on the in-plane translations.
        b[MEMBRANE_ROW][u] = dx;
        b[MEMBRANE_ROW + 1][v] = dy;
        b[MEMBRANE_ROW + 2][u] = dy;
        b[MEMBRANE_ROW + 2][v] = dx;
        // The drilling residual `θ_z − ω_z`, with `ω_z = ½(∂v/∂x − ∂u/∂y)`, so
        // the residual picks up its negative.
        b[DRILL_ROW][u] = 0.5 * dy;
        b[DRILL_ROW][v] = -0.5 * dx;
        b[DRILL_ROW][tz] = shape[i];
    }
    match setup {
        BendingSetup::Direct => {
            // `κ` on the independent fibre rotation — local DOFs 6i+3, 6i+4.
            for i in 0..n {
                let (dx, dy) = (dn[i][0], dn[i][1]);
                let (tx, ty) = (6 * i + 3, 6 * i + 4);
                b[BENDING_ROW][ty] = dx;
                b[BENDING_ROW + 1][tx] = -dy;
                b[BENDING_ROW + 2][ty] = dy;
                b[BENDING_ROW + 2][tx] = -dx;
            }
        }
        BendingSetup::Discrete(dk) => dk.bending_into(geom, g, &mut b[BENDING_ROW..DRILL_ROW])?,
    }
    Ok(w)
}

/// The transverse-shear rows of `B`, at Gauss point `g` of the **reduced**
/// geometry — the point the stiffness integrates them at, and the point a
/// deformation operator must sample them at for the two to agree. Returns the
/// integration weight `|J|·w_g` at `g`.
pub(crate) fn shear_b_into(
    cell: &KernelCell,
    frame: &[[f64; 3]; 3],
    g: usize,
    b: &mut ShellB,
) -> Result<f64> {
    let geom = &cell.geom;
    let n = geom.n_nodes;
    let side = 6 * n;
    for row in b[SHEAR_ROW..].iter_mut() {
        row[..side].fill(0.0);
    }
    let mut dn: ShellNodes2 = [[0.0; 2]; 4];
    let w = local_derivatives_into(cell, frame, g, &mut dn)?;
    let shape = cell.field.n(g);
    for i in 0..n {
        let (dx, dy) = (dn[i][0], dn[i][1]);
        let (wz, tx, ty) = (6 * i + 2, 6 * i + 3, 6 * i + 4);
        // `γ` on the deflection and the two fibre rotations.
        b[SHEAR_ROW][wz] = dx;
        b[SHEAR_ROW][ty] = shape[i];
        b[SHEAR_ROW + 1][wz] = dy;
        b[SHEAR_ROW + 1][tx] = -shape[i];
    }
    Ok(w)
}

/// `local += Σ_r modulus · b_rᵀ b_r · w` — the law of a strain whose modulus is
/// a single number: the drilling constraint (one row), and the transverse shear
/// (two rows sharing one).
pub(crate) fn accumulate_scalar(
    local: &mut ShellMatrix,
    b: &[[f64; MAX_SHELL_DOFS]],
    modulus: f64,
    w: f64,
    side: usize,
) {
    let k = modulus * w;
    for row in b {
        for a in 0..side {
            if row[a] == 0.0 {
                continue;
            }
            for col in 0..side {
                local[a * MAX_SHELL_DOFS + col] += k * row[a] * row[col];
            }
        }
    }
}

/// `local += Bᵀ D B · w` for an `N`-component strain: the three of membrane
/// and bending, the two of an oriented transverse shear.
///
pub(crate) fn accumulate<const N: usize>(
    local: &mut ShellMatrix,
    b: &[[f64; MAX_SHELL_DOFS]],
    d: &[[f64; N]; N],
    w: f64,
    side: usize,
) {
    // `D B` first: `N` rows, so the inner loop stays short and the intermediate
    // is what a reader can check against the law above. It lives on the stack —
    // this runs at every Gauss point of every cell.
    let mut db = [[0.0_f64; MAX_SHELL_DOFS]; N];
    for r in 0..N {
        for c in 0..side {
            db[r][c] = (0..N).map(|k| d[r][k] * b[k][c]).sum();
        }
    }
    for a in 0..side {
        let contributes = (0..N).any(|k| b[k][a] != 0.0);
        if !contributes {
            continue;
        }
        for bcol in 0..side {
            let acc: f64 = (0..N).map(|k| b[k][a] * db[k][bcol]).sum();
            local[a * MAX_SHELL_DOFS + bcol] += acc * w;
        }
    }
}

/// Carry a local element matrix to the global axes: `ke += Tᵀ K_loc T`, with `T`
/// block-diagonal, the local triad on each translation and rotation triplet.
///
pub(crate) fn to_global(
    local: &ShellMatrix,
    frame: &[[f64; 3]; 3],
    n_nodes: usize,
    ke: &mut [f64],
) {
    let side = 6 * n_nodes;
    // `T` maps global DOFs to local: its rows are the local axes.
    let t = |row: usize, col: usize| -> f64 {
        let (br, bc) = (row / 3, col / 3);
        if br != bc {
            return 0.0;
        }
        frame[row % 3][col % 3]
    };
    let mut lt: ShellMatrix = [0.0; MAX_SHELL_DOFS * MAX_SHELL_DOFS];
    for i in 0..side {
        for j in 0..side {
            let mut acc = 0.0;
            for k in 0..side {
                let tkj = t(k, j);
                if tkj != 0.0 {
                    acc += local[i * MAX_SHELL_DOFS + k] * tkj;
                }
            }
            lt[i * MAX_SHELL_DOFS + j] = acc;
        }
    }
    for i in 0..side {
        for j in 0..side {
            let mut acc = 0.0;
            for k in 0..side {
                let tki = t(k, i);
                if tki != 0.0 {
                    acc += tki * lt[k * MAX_SHELL_DOFS + j];
                }
            }
            ke[i * side + j] += acc;
        }
    }
}

crate::physics_operator! {
    /// Shell `Model` spanning **every** subspace of a *surface* `fespace`.
    /// Parent-level operator; material is supplied at assembly time.
    ///
    /// ```
    /// # use pyrucast::aggregate::Aggregate;
    /// # use pyrucast::atoms::{ElementType, Node};
    /// # use pyrucast::containers::finite_element_space::FiniteElementSpace;
    /// # use pyrucast::containers::mesh::{Mesh, SubMesh};
    /// # use pyrucast::containers::model::Model;
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # use pyrucast::models::shell::ShellFormulation;
    /// # use pyrucast::ops::model;
    /// # let coords = Handle::new(Coords::new(3).unwrap());
    /// # let n: Vec<Node> = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]
    /// #     .iter().map(|p| Node::create_in(coords.clone(), p).unwrap()).collect();
    /// # let mut sm = SubMesh::new(coords.clone(), ElementType::TRI3);
    /// # sm.add_cell(&[n[0].id(), n[1].id(), n[2].id()])?;
    /// # let fes = FiniteElementSpace::lagrange1(&Mesh::from_submesh(sm))?;
    /// # use pyrucast::models::symmetry::MaterialSymmetry;
    /// let m = model::shell(&fes, ShellFormulation::Thick, MaterialSymmetry::Isotropic)?;
    /// assert_eq!(m.len(), fes.len());
    /// # Ok::<(), pyrucast::PyrucastError>(())
    /// ```
    pub fn shell(
        fespace,
        formulation: ShellFormulation,
        symmetry: MaterialSymmetry = MaterialSymmetry::Isotropic,
    ) via SubModel::shell;
    python: "A shell: a surface carrying membrane forces and bending moments.\n\nOn a TRI3/QUA4 mesh in 3-D. Six unknowns per node (`u_x…u_z, r_x…r_z`), as\nfor a 3-D beam, so a shell and a space frame share nodes directly. The sixth —\nthe **drilling** rotation about the normal — is tied to the membrane's own\nin-plane rotation, which removes the singularity a flat facet would otherwise\nhave. An optional `rho` gives the mass matrix, on the translations only: the\nrotations carry no mass.\n\n# Parameters\n\n- `fespace`: the FE space, of surface cells in a 3-D `Coords`.\n- `formulation`:\n  - `\"thick\"` (Reissner-Mindlin), the general case, integrates the\n    transverse shear at **reduced** quadrature: at full quadrature it would\n    overwhelm the bending term by `1/h²` as the shell thins, and the element\n    would refuse to bend (shear locking). It takes an optional `k_s`, the\n    shear-correction factor (`5/6` by default).\n  - `\"kirchhoff\"` (DKT on a triangle, DKQ on a quadrangle), for thin shells,\n    has no transverse shear: `γ = 0` is imposed at the corners and along each\n    side, so the thin limit is exact by construction. It reports seven\n    generalized forces rather than nine.\n- `symmetry`: the material the section reads.\n  - `\"isotropic\"`: `E`, `nu`, `h` (the thickness).\n  - `\"orthotropic\"`: `E_1`, `E_2`, `nu_12`, `G_12` in the material axes,\n    then `G_13`, `G_23` for `\"thick\"`, then `h` and the fibre `V1X, V1Y, V1Z`.\n    The fibre is given in global axes and projected on each facet; it must\n    not be normal to one.\n\n# Returns\n\nA `Model` with one sub-model per subspace of `fespace`.\n\n# Raises\n\n- `ValueError` for an unknown `formulation` or `symmetry`.\n- `RuntimeError` if the cells are not a surface in a 3-D `Coords`, for an\n  `\"anisotropic\"` symmetry, or on a `MODEL_EMBEDDED` subspace."
}

// ─── Unit tests ──────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use crate::aggregate::Aggregate;
    use crate::atoms::{ElementType, Node};
    use crate::containers::finite_element_space::FiniteElementSpace;
    use crate::containers::mesh::{Mesh, SubMesh};
    use crate::coords::Coords;
    use crate::handle::Handle;
    use crate::models::kernel::reduce_cells;

    /// The unit triangle in the `z = 0` plane — the simplest facet.
    fn facet() -> Handle<SubFiniteElementSpace> {
        let coords = Handle::new(Coords::new(3).unwrap());
        let n: Vec<Node> = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]
            .iter()
            .map(|p| Node::create_in(coords.clone(), p).unwrap())
            .collect();
        let mut sm = SubMesh::new(coords, ElementType::TRI3);
        sm.add_cell(&[n[0].id(), n[1].id(), n[2].id()]).unwrap();
        FiniteElementSpace::lagrange1(&Mesh::from_submesh(sm))
            .unwrap()
            .get(0)
            .unwrap()
    }

    /// `local += Bᵀ D B · w`: with `B = I` on three columns and `D = I`, `w` is
    /// found back on the diagonal.
    #[test]
    fn accumulate_is_b_transpose_d_b() {
        let mut local: ShellMatrix = [0.0; MAX_SHELL_DOFS * MAX_SHELL_DOFS];
        let mut b = [[0.0_f64; MAX_SHELL_DOFS]; 3];
        for (k, row) in b.iter_mut().enumerate() {
            row[k] = 1.0;
        }
        let d = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        accumulate(&mut local, &b, &d, 2.0, 3);
        assert_eq!(local[MAX_SHELL_DOFS + 1], 2.0);
        assert_eq!(local[1], 0.0);
    }

    /// `ke += Tᵀ K_loc T`: an identity frame copies the local matrix.
    #[test]
    fn to_global_on_the_identity_frame_copies() {
        let identity = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        let mut local: ShellMatrix = [0.0; MAX_SHELL_DOFS * MAX_SHELL_DOFS];
        local[0] = 5.0;
        let mut ke = vec![0.0; 36];
        to_global(&local, &identity, 1, &mut ke);
        assert_eq!(ke[0], 5.0);
    }

    /// The tangential gradient is **already** in the plane: projecting it onto
    /// `e₁`, `e₂` is enough — no inverse, no second Jacobian. And the derived
    /// partition of unity makes the gradients sum to zero.
    #[test]
    fn local_derivatives_sum_to_zero() {
        reduce_cells(&facet(), |cell| {
            let geom = &cell.geom;
            let f = local_frame(geom)?;
            let mut d: ShellNodes2 = [[0.0; 2]; 4];
            local_derivatives_into(cell, &f, 0, &mut d)?;
            assert!((d[0][0] + d[1][0] + d[2][0]).abs() < 1e-12);
            Ok(0.0)
        })
        .unwrap();
    }

    /// The first node is the origin, the first edge the `x` axis: a flat facet
    /// fits in two numbers per node.
    #[test]
    fn local_coords_put_the_first_edge_on_x() {
        reduce_cells(&facet(), |cell| {
            let geom = &cell.geom;
            let f = local_frame(geom)?;
            let mut p: ShellNodes2 = [[0.0; 2]; 4];
            local_coords_into(geom, &f, &mut p);
            assert_eq!(p[0], [0.0, 0.0]);
            assert!((p[1][0] - 1.0).abs() < 1e-12 && p[1][1].abs() < 1e-12);
            Ok(0.0)
        })
        .unwrap();
    }

    /// Each row block of `B` reads **its** degrees of freedom: the membrane the
    /// in-plane translations, the bending the fibre rotations, the drilling the
    /// rotation about the normal. The out-of-plane deflection appears in none of
    /// the three — it belongs to the shear, integrated elsewhere.
    #[test]
    fn each_block_of_b_reads_its_own_degrees_of_freedom() {
        reduce_cells(&facet(), |cell| {
            let geom = &cell.geom;
            let f = local_frame(geom)?;
            let mut b: ShellB = [[0.0; MAX_SHELL_DOFS]; SHELL_STRAINS];
            b_into(cell, &f, &BendingSetup::Direct, 0, &mut b)?;
            // Membrane: the first node's `u`, never its deflection `w`.
            assert!(b[MEMBRANE_ROW][0] != 0.0);
            assert_eq!(b[MEMBRANE_ROW][2], 0.0);
            // Bending: the fibre rotations, never the translations.
            assert!(b[BENDING_ROW + 2][3] != 0.0 || b[BENDING_ROW + 2][4] != 0.0);
            assert_eq!(b[BENDING_ROW][0], 0.0);
            // Drilling: `θ_z` equals the shape function, and a **whole-body**
            // rotation about the normal costs nothing — which is what a
            // diagonal penalty would have missed.
            assert!(b[DRILL_ROW][5] != 0.0);
            let drill: f64 = (0..geom.n_nodes).map(|i| b[DRILL_ROW][6 * i + 5]).sum();
            assert!((drill - 1.0).abs() < 1e-12); // partition of unity
            Ok(0.0)
        })
        .unwrap();
    }

    /// The shear rows, on the other hand, read the deflection — and it is the
    /// reduced point that carries them.
    #[test]
    fn the_shear_rows_read_the_deflection() {
        reduce_cells(&facet(), |cell| {
            let geom = &cell.geom;
            let f = local_frame(geom)?;
            let mut b: ShellB = [[0.0; MAX_SHELL_DOFS]; SHELL_STRAINS];
            shear_b_into(cell, &f, 0, &mut b)?;
            assert!(b[SHEAR_ROW][2] != 0.0 || b[SHEAR_ROW + 1][2] != 0.0);
            Ok(0.0)
        })
        .unwrap();
    }

    /// A shell is a surface in space: a facet laid in a 2-D configuration has
    /// no normal to read, and `Shell::new` refuses it at construction.
    #[test]
    fn shell_new_refuses_a_plane_in_the_plane() {
        let coords = Handle::new(Coords::new(2).unwrap());
        let n: Vec<Node> = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]
            .iter()
            .map(|p| Node::create_in(coords.clone(), p).unwrap())
            .collect();
        let mut sm = SubMesh::new(coords, ElementType::TRI3);
        sm.add_cell(&[n[0].id(), n[1].id(), n[2].id()]).unwrap();
        let fes = FiniteElementSpace::lagrange1(&Mesh::from_submesh(sm)).unwrap();
        let err = Shell::new(
            fes.get(0).unwrap(),
            ShellFormulation::Thick,
            MaterialSymmetry::Isotropic,
        )
        .err()
        .unwrap();
        assert!(format!("{err}").contains("surface in space"), "{err}");
    }
}
