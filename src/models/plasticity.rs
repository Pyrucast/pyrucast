//! Rate-independent elastoplasticity — the physics, for **any** yield law.
//!
//! Same kinematics and DOFs as [`crate::models::elasticity`] (displacement
//! `u_x, u_y(, u_z)`, nodal force `f_x, …`), and the **same elastic stiffness**
//! as iteration operator: the non-linearity lives entirely in the behaviour
//! integration.
//!
//! The **yield law** is an attribute, [`PlasticLaw`], not a physics of its own —
//! von Mises (perfect or isotropically hardening), Drucker-Prager, Ottosen all
//! share these DOFs, this state and this incremental montage, differing only in
//! their surface and flow rule. Each law's return map lives in
//! [`crate::models::plasticity::law`]; the material components it needs are declared
//! there too, so this file never grows when a law is added.
//!
//! The integration is history-dependent and uses the **incremental montage**
//! A → B: the end-of-step strain `ε(B)` comes in as `deformation`, while the
//! converged state at the start of the step A — the stress `σ(A)`, the plastic
//! strain `ε_p(A)`, the cumulated `p(A)` and the strain `ε(A)` — comes in as
//! `prev` (the previous step's output, or the **rest state** on the first step,
//! where A is the reference configuration). The elastic predictor is
//! `σ_trial = C:(ε(B) − ε_p(A))`, the moduli of B applied to the elastic strain
//! — the convention of every law (see [`Behavior`]),
//! which keeps the stress secant when the moduli depend on temperature. With
//! constant moduli it is the incremental `σ(A) + C:Δε`. The output echoes the
//! full-3-D `ε(B)` so it is a complete `prev` for the next step.
//!
//! State is always carried in **full 3-D** (six `eps_p_*` components) regardless
//! of the 2-D/3-D kinematics, which keeps the radial return identical across plane
//! stress / plane strain / axisymmetric / solid; only the input strain
//! reconstruction and the output stress projection differ — the one index map
//! `[xx, yy, zz, xy] → [xx, yy, zz, yz, xz, xy]` of every 2-D kinematics.
//!
//! In 2-D the `zz` the law reads is fully known in plane strain (the
//! out-of-plane strain, zero from the displacement) and on a body of revolution
//! (the hoop `ε_θθ = u_r/r`, *measured* by
//! [`crate::ops::element_field::deformation`](fn@crate::ops::element_field::deformation));
//! plane stress reads past it and solves it so that `σ_zz = 0`.
//!
//! Following the locked architecture decision — non-linear algorithms are
//! orchestrated in Python, not in Rust — the Newton
//! loop driving these increments lives in Python; this module provides the
//! point-wise constitutive update **and** the consistent algorithmic tangent
//! `D_alg` (emitted alongside the stress, consumed by
//! [`crate::ops::matrix::tangent`]) for quadratic convergence.

pub mod drucker_prager;
pub mod gurson;
pub mod law;
pub mod ottosen;
pub mod viscous;
pub mod von_mises;

use crate::containers::element_field::SubElementField;
use crate::containers::field::SubField;
use crate::containers::finite_element_space::SubFiniteElementSpace;
use crate::dump::DumpOptions;
use crate::error::Result;
use crate::handle::Handle;
use crate::models::continuum::Continuum;
use crate::models::owned_components;
use crate::models::symmetry::MaterialSymmetry;
use crate::models::tensor::Kinematics;
use crate::models::tensor::{dual_name, primal_name};
use crate::models::tensor::{stress_count, voigt_slots, voigt_stress};
use crate::models::ZoneLayout;
use crate::models::{no_kernel, KernelState};
use crate::models::{Behavior, CellGeom, Physics, StrainOperator, SubModelKind};
use crate::models::{ElementLayout, MatrixKind};
use crate::ops::element_field::StrainMeasure;
use law::{MatParams, PlasticLaw, PrevState, MAX_INTERNAL_VARS};
use serde::{Deserialize, Serialize};

/// Full 3-D tensor component suffixes, in the internal state order
/// `[xx, yy, zz, yz, xz, xy]` (off-diagonals are **tensor** strains, `ε_ij`).
use crate::models::plasticity::law::TENSOR_SUFFIXES;
/// Index pairs `(i, j)` matching [`TENSOR_SUFFIXES`].
const TENSOR_PAIRS: [(usize, usize); 6] = [(0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1)];

/// Internal-state component names: plastic strain tensor `eps_p_*` (six,
/// always 3-D) followed by the cumulated plastic strain `p`.
fn state_names() -> Vec<String> {
    let mut v: Vec<String> = TENSOR_SUFFIXES
        .iter()
        .map(|s| format!("eps_p_{s}"))
        .collect();
    v.push("p".into());
    v
}

/// Extra state echoed for the incremental montage so the output is a **complete
/// `prev`**: the full-3-D end-of-step strain `ε(B)` (six components, so `ε(A)`
/// is recoverable next step), under the name of the measure the law reads
/// (`eps`, `E`, `H`). The stress needs no echo: its Voigt dual carries every
/// non-zero component, the out-of-plane `zz` included in 2-D.
fn echo_names(continuum: &Continuum) -> Vec<String> {
    let strain = continuum.measure().prefix();
    TENSOR_SUFFIXES
        .iter()
        .map(|s| format!("{strain}_{s}"))
        .collect()
}

/// Elastoplasticity on an FE subspace, under one yield law ([`PlasticLaw`]).
///
/// Holds the same supports as [`crate::models::elasticity::Elasticity`];
/// material (`E`, `nu` and what the law demands) is supplied at assembly /
/// integration time.
///
/// ```
/// # use pyrucast::aggregate::Aggregate;
/// # use pyrucast::atoms::{ElementType, Node};
/// # use pyrucast::containers::finite_element_space::FiniteElementSpace;
/// # use pyrucast::containers::mesh::{Mesh, SubMesh};
/// # use pyrucast::coords::Coords;
/// # use pyrucast::handle::Handle;
/// # use pyrucast::models::tensor::Kinematics;
/// # use pyrucast::models::SubModelKind;
/// # let coords = Handle::new(Coords::new(2).unwrap());
/// # let n: Vec<Node> = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]
/// #     .iter().map(|p| Node::create_in(coords.clone(), p).unwrap()).collect();
/// # let mut sm = SubMesh::new(coords.clone(), ElementType::TRI3);
/// # sm.add_cell(&[n[0].id(), n[1].id(), n[2].id()]).unwrap();
/// # let fes = FiniteElementSpace::lagrange1(&Mesh::from_submesh(sm)).unwrap();
/// # let zone = fes.get(0).unwrap();
/// # use pyrucast::models::plasticity::Plasticity;
/// # use pyrucast::models::plasticity::law::PlasticLaw;
/// # use pyrucast::ops::element_field::StrainMeasure;
/// // A zone's elastoplastic physics: its law decides the material it
/// // demands and the state it carries.
/// let p = Plasticity::new(
///     zone.clone(), Kinematics::PlaneStrain, PlasticLaw::Perfect, StrainMeasure::Linear)?;
/// assert!(p.material_components().contains(&"sigma_y".to_string()));
/// # Ok::<(), pyrucast::PyrucastError>(())
/// ```
#[derive(Clone, Serialize, Deserialize)]
pub struct Plasticity {
    pub(crate) continuum: Continuum,
    pub(crate) law: PlasticLaw,
}

impl Plasticity {
    /// Elastoplasticity under the yield law `law`, on an FE subspace with the
    /// given 2-D/3-D kinematics, the law reading `strain_measure`. Errors
    /// if `kinematics` is inconsistent with the space dimension (same rule as
    /// [`crate::models::elasticity::Elasticity::new`]), or if `strain_measure` is not
    /// a law input.
    ///
    /// ```
    /// # use pyrucast::aggregate::Aggregate;
    /// # use pyrucast::atoms::{ElementType, Node};
    /// # use pyrucast::containers::finite_element_space::FiniteElementSpace;
    /// # use pyrucast::containers::mesh::{Mesh, SubMesh};
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # use pyrucast::models::tensor::Kinematics;
    /// # use pyrucast::models::SubModelKind;
    /// # use pyrucast::ops::element_field::StrainMeasure;
    /// # let coords = Handle::new(Coords::new(2).unwrap());
    /// # let n: Vec<Node> = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]
    /// #     .iter().map(|p| Node::create_in(coords.clone(), p).unwrap()).collect();
    /// # let mut sm = SubMesh::new(coords.clone(), ElementType::TRI3);
    /// # sm.add_cell(&[n[0].id(), n[1].id(), n[2].id()]).unwrap();
    /// # let fes = FiniteElementSpace::lagrange1(&Mesh::from_submesh(sm)).unwrap();
    /// # let zone = fes.get(0).unwrap();
    /// # use pyrucast::models::plasticity::Plasticity;
    /// # use pyrucast::models::plasticity::law::PlasticLaw;
    /// // Perfect von Mises: `sigma_y` on top of elasticity.
    /// let p = Plasticity::new(
    ///     zone.clone(), Kinematics::PlaneStrain, PlasticLaw::Perfect, StrainMeasure::Linear)?;
    /// assert_eq!(p.material_components().len(), 3); // E, nu, sigma_y
    /// // The law declares the material it demands: isotropic hardening adds `H`.
    /// let h = Plasticity::new(
    ///     zone.clone(), Kinematics::PlaneStrain, PlasticLaw::Isotropic, StrainMeasure::Linear)?;
    /// assert!(h.material_components().contains(&"H".to_string()));
    /// // A solid model on a 2-D zone is refused.
    /// assert!(Plasticity::new(
    ///     zone.clone(), Kinematics::Full3D, PlasticLaw::Perfect, StrainMeasure::Linear).is_err());
    /// # Ok::<(), pyrucast::PyrucastError>(())
    /// ```
    pub fn new(
        fespace: Handle<SubFiniteElementSpace>,
        kinematics: Kinematics,
        law: PlasticLaw,
        strain_measure: StrainMeasure,
    ) -> Result<Self> {
        Ok(Self {
            continuum: Continuum::new(fespace, kinematics, "Plasticity")?
                .with_measure(strain_measure, "Plasticity")?,
            law,
        })
    }
}

impl Plasticity {
    /// The preamble common to both point kernels: the matter read by
    /// position, `ε(B)`, and the state at A rebuilt in full 3-D.
    ///
    /// Passed by closure because `PrevState` borrows a stack array — and generic,
    /// hence monomorphized: no virtual call gets in here.
    fn with_law_inputs<R>(
        &self,
        lay: &ZoneLayout,
        deformation: &[f64],
        prev: &[f64],
        material: &[f64],
        f: impl FnOnce(&MatParams, &[f64; 6], &PrevState) -> Result<R>,
    ) -> Result<R> {
        let d = self.continuum.space_dim();
        let params = MatParams::new(material, &lay.material, &lay.optional_material);

        // End-of-step strain ε(B), and the Voigt slots it shares with σ.
        let slots = voigt_slots(d);
        let eps_b = read_tensor(deformation, &lay.deformation, slots);

        // The state at A, in `state_reads` order: ε(A), σ(A), ε_p(A), p, then
        // the law's own variables.
        let n_stress = slots.len();
        let (i_sigma, i_eps_p, i_p, i_vars) = (6, 6 + n_stress, 12 + n_stress, 13 + n_stress);
        let mut vars = [0.0_f64; MAX_INTERNAL_VARS];
        let n_vars = lay.state.len() - i_vars;
        for (k, v) in vars[..n_vars].iter_mut().enumerate() {
            *v = prev[lay.state[i_vars + k] as usize];
        }
        let prev_state = PrevState {
            eps: read_tensor(prev, &lay.state[..6], &[0, 1, 2, 3, 4, 5]),
            sigma: read_tensor(prev, &lay.state[i_sigma..], slots),
            eps_p: read_tensor(prev, &lay.state[i_eps_p..], &[0, 1, 2, 3, 4, 5]),
            p: prev[lay.state[i_p] as usize],
            vars: &vars[..n_vars],
        };
        f(&params, &eps_b, &prev_state)
    }
}

impl SubModelKind for Plasticity {
    fn primal_vars(&self) -> Vec<String> {
        (0..self.continuum.space_dim()).map(primal_name).collect()
    }

    fn dual_vars(&self) -> Vec<String> {
        (0..self.continuum.space_dim()).map(dual_name).collect()
    }

    fn as_behavior(&self) -> Option<&dyn Behavior> {
        Some(self)
    }

    fn physics(&self) -> &'static [Physics] {
        &[Physics::Mechanical]
    }

    fn label(&self) -> &'static str {
        "Plasticity"
    }

    fn render(&self, _opts: &DumpOptions) -> String {
        let primal = self.primal_vars().join(", ");
        let dual = self.dual_vars().join(", ");
        let submesh = self.continuum.fespace.read().submesh();
        let n = submesh.read().node_index().len();
        format!(
            "SubModel<Plasticity({:?})>\n  primal var(s): {primal}\n  dual var(s):   {dual}\n  \
             support: {n} node(s)",
            self.continuum.kinematics()
        )
    }

    fn fespace(&self) -> Option<&Handle<SubFiniteElementSpace>> {
        Some(self.continuum.fespace())
    }

    fn material_components(&self) -> Vec<String> {
        owned_components(self.law.material_components())
    }

    /// `alpha` (thermal expansion) and `rho` (density) — the same pair
    /// [`elasticity`](crate::models::elasticity) accepts, and for the same
    /// reasons.
    ///
    /// `alpha` is read by an **ancillary** operator,
    /// [`thermal_strain`](fn@crate::ops::element_field::thermal_strain), which
    /// subtracts the expansion before the mechanical law sees anything: the
    /// return mapping never touches it. Leaving it out therefore excluded
    /// thermal expansion from plasticity and damage for no reason at all —
    /// `material_field` drops a component the physics does not declare, so the
    /// operator then found no zone carrying it.
    ///
    /// `rho` is required only by the mass matrix, never by the
    /// stiffness/behaviour assembly.
    ///
    /// One exception, and it is a **name** collision rather than a design:
    /// Drucker-Prager already requires `alpha` for the pressure sensitivity of
    /// its yield surface. There is one slot of that name, the required meaning
    /// wins, and thermal expansion is therefore out of reach for that law
    /// alone.
    fn optional_material_components(&self) -> &'static [&'static str] {
        // A law may accept constitutive parameters it can do without. The
        // general Drucker-Prager surface is nine numbers, of which six default
        // to the simple cone — see [`crate::models::plasticity::drucker_prager`].
        // They ride the optional channel so that a three-parameter kinematics stays
        // writable in three numbers.
        self.law.as_law().optional_material_components()
    }

    /// The same kernels as elasticity, hence the same state reads.
    fn element_state_reads(&self, kind: MatrixKind) -> Vec<String> {
        self.continuum.element_state_reads(kind)
    }

    fn matrices(&self) -> &'static [MatrixKind] {
        &[
            MatrixKind::Stiffness,
            MatrixKind::Mass,
            MatrixKind::Geometric,
            MatrixKind::Tangent,
        ]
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
            (MatrixKind::Stiffness, _) => self.element_stiffness(geoms, material, lay, ke),
            (MatrixKind::Mass, _) => self.element_mass(geoms, material, lay, ke),
            (MatrixKind::Geometric, KernelState::State(state)) => {
                self.element_geometric(geoms, material, lay, state, ke)
            }
            (
                MatrixKind::Tangent,
                KernelState::Behavior {
                    lay: zone,
                    deformation,
                    prev,
                    dt,
                },
            ) => self.element_tangent(geoms, zone, deformation, prev, material, *dt, ke),
            (kind, _) => Err(no_kernel(self.label(), kind)),
        }
    }
}

/// The cell kernels [`SubModelKind::element_matrix`] dispatches to, one
/// per matrix kind.
impl Plasticity {
    fn element_stiffness(
        &self,
        geoms: &[CellGeom],
        material: &SubElementField,
        lay: &ElementLayout,
        ke: &mut [f64],
    ) -> Result<()> {
        let geom = &geoms[0];
        // The plain "stiffness" kernel is the *elastic* stiffness (the simple
        // iteration operator). The consistent algorithmic tangent `K_t` is a
        // separate operator — see [`element_tangent`](Self::element_tangent) and
        // [`crate::ops::matrix::tangent`]. Reuse the elasticity element kernel
        // verbatim; it reads only `E` and `nu` from the material.
        let mat = material;
        self.continuum.element_stiffness(
            geom,
            mat,
            lay,
            crate::models::symmetry::MaterialSymmetry::Isotropic,
            ke,
        )
    }

    fn element_mass(
        &self,
        geoms: &[CellGeom],
        material: &SubElementField,
        lay: &ElementLayout,
        ke: &mut [f64],
    ) -> Result<()> {
        let geom = &geoms[0];
        let mat = material;
        self.continuum.element_mass(geom, mat, lay, ke)
    }

    fn element_geometric(
        &self,
        geoms: &[CellGeom],
        _material: &SubElementField,
        lay: &ElementLayout,
        state: &SubElementField,
        ke: &mut [f64],
    ) -> Result<()> {
        let geom = &geoms[0];
        let stress = state;
        self.continuum.element_geometric(geom, stress, lay, ke)
    }

    // A tangent reads the geometry, both layouts, both states, the
    // material and the step.
    #[allow(clippy::too_many_arguments)]
    fn element_tangent(
        &self,
        geoms: &[CellGeom],
        lay: &ZoneLayout,
        deformation: &SubElementField,
        prev: &SubElementField,
        material: &SubElementField,
        dt: f64,
        ke: &mut [f64],
    ) -> Result<()> {
        self.continuum
            .element_tangent_of(self, geoms, lay, deformation, prev, material, dt, ke)
    }
}

impl Behavior for Plasticity {
    /// The isotropic `D` its elastic predictor uses, read from `E` and `nu`.
    fn elastic_operator(&self) -> Option<(&Continuum, MaterialSymmetry)> {
        Some((&self.continuum, MaterialSymmetry::Isotropic))
    }

    fn behavior_output_components(&self) -> Vec<String> {
        let mut comps = self.continuum.stress_names();
        comps.extend(state_names());
        comps.extend(echo_names(&self.continuum));
        // The law's **own** internal variables (a back stress, a damage…), which
        // is how a law grows its state without any other file changing.
        comps.extend(self.law.internal_names());
        comps
    }

    /// Zero everywhere, **except** the internal variables a law starts from a
    /// material constant — Gurson's porosity `f_0`, which the law declares
    /// through `initial_internal_sources`.
    ///
    /// Seeding them here, once per zone before the first step, is what lets the
    /// return map read `prev.var(0)` unconditionally: no law has to recognise a
    /// first step at a Gauss point.
    /// True for the creep and viscoplastic laws, whose answer depends on how
    /// long the step lasted.
    fn tangent_source(&self) -> crate::models::TangentSource {
        self.law.tangent_source()
    }

    fn requires_dt(&self) -> bool {
        self.law.is_viscous()
    }

    fn initial_state(&self, material: &SubElementField) -> Result<SubElementField> {
        let mut state = SubElementField::new(
            self.continuum.fespace().clone(),
            self.behavior_output_components(),
        )?;
        let sources = self.law.as_law().initial_internal_sources();
        if sources.is_empty() {
            return Ok(state);
        }
        for (var, source) in self.law.internal_names().iter().zip(sources) {
            let slot = state.component_index_or_err(var)?;
            let from = material.component_index_or_err(source)?;
            for cell in 0..state.cell_count() {
                for g in 0..state.gauss_count() {
                    state.set(cell, g, slot, material.get(cell, g, from)?)?;
                }
            }
        }
        Ok(state)
    }

    /// Incremental radial-return at one Gauss point. Output layout =
    /// stress (Voigt, `v`: 4 in 2-D, 6 in 3-D) + plastic strain `eps_p` (full
    /// 3-D tensor, 6) + cumulated plastic strain `p` (1) + echoed strain `ε(B)`
    /// (full 3-D, 6), matching `stress_names ++ state_names ++ echo_names`.
    fn deformation_reads(&self) -> Vec<String> {
        self.continuum.strain_reads()
    }

    fn strain_operator(&self) -> StrainOperator {
        StrainOperator::Deformation(self.continuum.measure())
    }

    /// What the law reads back from the state at A: the echoed strain ε(A), the
    /// stress σ(A) (its Voigt dual), the plastic strain ε_p(A), the cumulated
    /// `p`, then the law's own variables — a **subset of what this same physics
    /// wrote** last step, so a missing one is a real inconsistency, caught once
    /// per zone.
    fn state_reads(&self) -> Vec<String> {
        let mut v = echo_names(&self.continuum);
        v.extend(self.continuum.stress_names());
        v.extend(state_names());
        v.extend(self.law.internal_names());
        v
    }

    fn integrate_point(
        &self,
        _geom: &CellGeom,
        _g: usize,
        lay: &ZoneLayout,
        deformation: &[f64],
        prev: &[f64],
        material: &[f64],
        dt: f64,
        out: &mut [f64],
    ) -> Result<()> {
        self.with_law_inputs(
            lay,
            deformation,
            prev,
            material,
            |params, eps_b, prev_state| {
                let d = self.continuum.space_dim();
                let (step, eps_b_full) = self.law.as_law().incremental_step(
                    eps_b,
                    prev_state,
                    params,
                    self.continuum.kinematics(),
                    dt,
                )?;

                let v = stress_count(d);
                for r in 0..v {
                    out[r] = voigt_stress(&step.sigma, d, r);
                }
                out[v..v + 6].copy_from_slice(&step.eps_p); // ε_p(B)
                out[v + 6] = step.p; // p(B)

                // Echo the full-3-D end-of-step strain ε(B), so `prev` carries
                // ε(A) next step (in plane stress this includes the solved
                // out-of-plane ε_zz).
                out[v + 7..v + 13].copy_from_slice(&eps_b_full);
                let base = v + 13;
                // The law's own internal variables, right after the common state.
                for (i, value) in step.internal().iter().enumerate() {
                    out[base + i] = *value;
                }
                Ok(())
            },
        )
    }

    /// The algorithmic modulus `D_alg` at the point — the derivative of the
    /// **step** `ε(B) ↦ σ(B)` at frozen state A, not a tangent to a surface at a
    /// point. That is why it receives exactly `integrate_point`'s inputs: both
    /// ends of the step are in its definition, and a law differentiated by finite
    /// differences literally replays its radial return from `prev`.
    ///
    /// It is called only by `ops::matrix::tangent`, never by COMP: that is the
    /// whole point of the split, since eight laws out of ten pay for it twelve
    /// retours radiaux.
    fn tangent_point(
        &self,
        _geom: &CellGeom,
        _g: usize,
        lay: &ZoneLayout,
        deformation: &[f64],
        prev: &[f64],
        material: &[f64],
        dt: f64,
        d: &mut [[f64; 6]; 6],
    ) -> Result<()> {
        self.with_law_inputs(
            lay,
            deformation,
            prev,
            material,
            |params, eps_b, prev_state| {
                // The step first: in plane stress, it is the step that resolves the
                // out-of-plane component the tangent then evaluates.
                let (_, eps_b_full) = self.law.as_law().incremental_step(
                    eps_b,
                    prev_state,
                    params,
                    self.continuum.kinematics(),
                    dt,
                )?;
                let d3 =
                    self.law
                        .as_law()
                        .consistent_tangent(&eps_b_full, prev_state, params, dt)?;
                crate::models::symmetry::reduce_to_model_into(&d3, self.continuum.kinematics(), d);
                Ok(())
            },
        )
    }
}

// The constitutive core — the elastic predictor, the return maps, the
// plane-stress secant loop and the consistent tangents — lives in
// [`crate::models::plasticity::law`], shared by every yield law. What remains here is
// the physics: the DOFs, the layouts, and the plumbing between the field
// components and the full-3-D state the laws work in.

// ─── Field <-> array plumbing ────────────────────────────────────────────────

/// Scatter a row's values into a full 3-D tensor, by slot.
///
/// The one shape every state read takes: `idx` says where each component sits in
/// the row (resolved once for the zone), `slots` where it belongs in the tensor.
fn read_tensor(row: &[f64], idx: &[u32], slots: &[usize]) -> [f64; 6] {
    let mut t = [0.0_f64; 6];
    for (r, &slot) in slots.iter().enumerate() {
        t[slot] = row[idx[r] as usize];
    }
    t
}

/// Map a `(i, j)` tensor pair to its index in [`TENSOR_SUFFIXES`]; kept for
/// readers cross-checking the layout against [`TENSOR_PAIRS`].
#[allow(dead_code)]
fn tensor_index(i: usize, j: usize) -> usize {
    TENSOR_PAIRS
        .iter()
        .position(|&(a, b)| (a, b) == (i.min(j), i.max(j)))
        .expect("valid tensor pair")
}

// ─── Unit tests ──────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    /// The rest state of `d` on its material — the `prev` of a first step,
    /// which the behaviour operator materializes for a caller who has none.
    fn rest<B: Behavior>(b: &B, mat: &Handle<SubElementField>) -> Handle<SubElementField> {
        Handle::new(b.initial_state(&mat.read()).unwrap())
    }
    use crate::aggregate::Aggregate;
    use crate::atoms::{ElementType, Node, NodeId};
    use crate::containers::field::SubField;
    use crate::containers::finite_element_space::FiniteElementSpace;
    use crate::containers::mesh::{Mesh, SubMesh};
    use crate::coords::Coords;
    use crate::handle::Handle;
    use crate::models::tensor;

    fn unit_quad(kinematics: Kinematics) -> Plasticity {
        let coords = Handle::new(Coords::new(2).unwrap());
        let a = Node::create_in(coords.clone(), &[0.0, 0.0]).unwrap();
        let b = Node::create_in(coords.clone(), &[1.0, 0.0]).unwrap();
        let c = Node::create_in(coords.clone(), &[1.0, 1.0]).unwrap();
        let dd = Node::create_in(coords.clone(), &[0.0, 1.0]).unwrap();
        let mut mesh = Mesh::from_submesh(SubMesh::new(coords, ElementType::QUA4));
        mesh.add_cell(&[a.id(), b.id(), c.id(), dd.id()]).unwrap();
        let fes = FiniteElementSpace::lagrange1(&mesh).unwrap();
        Plasticity::new(
            fes.get(0).unwrap(),
            kinematics,
            PlasticLaw::Perfect,
            StrainMeasure::Linear,
        )
        .unwrap()
    }

    fn unit_hex() -> Plasticity {
        let coords = Handle::new(Coords::new(3).unwrap());
        let p = |x: f64, y: f64, z: f64| Node::create_in(coords.clone(), &[x, y, z]).unwrap();
        let n = [
            p(0.0, 0.0, 0.0),
            p(1.0, 0.0, 0.0),
            p(1.0, 1.0, 0.0),
            p(0.0, 1.0, 0.0),
            p(0.0, 0.0, 1.0),
            p(1.0, 0.0, 1.0),
            p(1.0, 1.0, 1.0),
            p(0.0, 1.0, 1.0),
        ];
        let mut mesh = Mesh::from_submesh(SubMesh::new(coords, ElementType::HEX8));
        mesh.add_cell(&n.iter().map(|x| x.id()).collect::<Vec<_>>())
            .unwrap();
        let fes = FiniteElementSpace::lagrange1(&mesh).unwrap();
        Plasticity::new(
            fes.get(0).unwrap(),
            Kinematics::Full3D,
            PlasticLaw::Perfect,
            StrainMeasure::Linear,
        )
        .unwrap()
    }

    fn material(pl: &Plasticity, e: f64, nu: f64, sy: f64) -> Handle<SubElementField> {
        let mut mat = SubElementField::new(
            pl.continuum.fespace().clone(),
            vec!["E".into(), "nu".into(), "sigma_y".into()],
        )
        .unwrap();
        mat.set_uniform("E", e).unwrap();
        mat.set_uniform("nu", nu).unwrap();
        mat.set_uniform("sigma_y", sy).unwrap();
        Handle::new(mat)
    }

    #[test]
    fn vars_and_model_validation() {
        let pl = unit_quad(Kinematics::PlaneStrain);
        assert_eq!(pl.primal_vars(), vec!["u_x", "u_y"]);
        assert_eq!(pl.dual_vars(), vec!["f_x", "f_y"]);
        assert_eq!(
            pl.material_components(),
            owned_components(PlasticLaw::Perfect.material_components())
        );
    }

    /// Below yield the response is purely elastic: equivalent stress < σ_y and
    /// no plastic strain accumulates.
    #[test]
    fn elastic_below_yield_solid() {
        let pl = unit_hex();
        let (e, nu, sy) = (210_000.0, 0.3, 250.0);
        let mat = material(&pl, e, nu, sy);
        // Small uniaxial strain well below yield (σ ≈ E·ε = 21 MPa < 250).
        let mut strain = SubElementField::new(
            pl.continuum.fespace().clone(),
            TENSOR_SUFFIXES.iter().map(|s| format!("eps_{s}")).collect(),
        )
        .unwrap();
        strain.set_uniform("eps_xx", 1e-4).unwrap();
        let strain = Handle::new(strain);
        let out = pl
            .integrate_behavior(&strain, &rest(&pl, &mat), &mat, 0.0)
            .unwrap();
        // Confined uniaxial *strain* (only ε_xx ≠ 0): σ_xx = (λ+2μ)·ε.
        let (lambda, mu) = crate::models::continuum::elastic::lame(e, nu);
        for g in 0..out.gauss_count() {
            assert!(
                (out.value(0, g, "sigma_xx").unwrap() - (lambda + 2.0 * mu) * 1e-4).abs() < 1e-6
            );
            assert!(out.value(0, g, "p").unwrap().abs() < 1e-14);
        }
    }

    /// Beyond yield the von Mises equivalent stress is capped at σ_y (perfect
    /// plasticity plateau) and `p` grows.
    #[test]
    fn yields_and_caps_at_sigma_y_solid() {
        let pl = unit_hex();
        let (e, nu, sy) = (210_000.0, 0.3, 250.0);
        let mat = material(&pl, e, nu, sy);
        // Large uniaxial strain (elastic trial ≈ 2100 MPa ≫ 250).
        let mut strain = SubElementField::new(
            pl.continuum.fespace().clone(),
            TENSOR_SUFFIXES.iter().map(|s| format!("eps_{s}")).collect(),
        )
        .unwrap();
        strain.set_uniform("eps_xx", 1e-2).unwrap();
        let strain = Handle::new(strain);
        let out = pl
            .integrate_behavior(&strain, &rest(&pl, &mat), &mat, 0.0)
            .unwrap();
        for g in 0..out.gauss_count() {
            let s = [
                out.value(0, g, "sigma_xx").unwrap(),
                out.value(0, g, "sigma_yy").unwrap(),
                out.value(0, g, "sigma_zz").unwrap(),
                out.value(0, g, "sigma_yz").unwrap(),
                out.value(0, g, "sigma_xz").unwrap(),
                out.value(0, g, "sigma_xy").unwrap(),
            ];
            assert!(
                (tensor::von_mises_stress(&s) - sy).abs() < 1e-3,
                "q = {}",
                tensor::von_mises_stress(&s)
            );
            assert!(out.value(0, g, "p").unwrap() > 0.0);
        }
    }

    /// Plane stress drives σ_zz to zero, and below yield the in-plane stress
    /// matches the linear plane-stress solution.
    #[test]
    fn plane_stress_zero_out_of_plane_and_matches_elastic() {
        let pl = unit_quad(Kinematics::PlaneStress);
        let (e, nu, sy) = (210_000.0, 0.3, 1e9); // huge σ_y ⇒ stays elastic
        let mat = material(&pl, e, nu, sy);
        let eps0 = 1e-3;
        let mut strain =
            SubElementField::new(pl.continuum.fespace().clone(), pl.continuum.strain_reads())
                .unwrap();
        strain.set_uniform("eps_xx", eps0).unwrap();
        // An out-of-plane strain plane stress reads past: it solves its own.
        strain.set_uniform("eps_zz", 0.5).unwrap();
        let strain = Handle::new(strain);
        let out = pl
            .integrate_behavior(&strain, &rest(&pl, &mat), &mat, 0.0)
            .unwrap();
        // Linear plane stress uniaxial-strain: σ_xx = E/(1-ν²)·ε, σ_yy = ν·σ_xx,
        // and the solved ε_zz = −ν/(1−ν)·ε echoed in the state.
        let c = e / (1.0 - nu * nu);
        for g in 0..out.gauss_count() {
            assert!((out.value(0, g, "sigma_xx").unwrap() - c * eps0).abs() < 1e-3);
            assert!((out.value(0, g, "sigma_yy").unwrap() - c * nu * eps0).abs() < 1e-3);
            assert!(out.value(0, g, "sigma_zz").unwrap().abs() < 1e-6);
            let ezz = -nu / (1.0 - nu) * eps0;
            assert!((out.value(0, g, "eps_zz").unwrap() - ezz).abs() < 1e-12);
        }
    }

    /// Plane strain reads the out-of-plane strain and answers with `σ_zz` in its
    /// Voigt dual, third of `[xx, yy, zz, xy]`: an elastic `εzz = −10⁻⁴` alone
    /// gives the Lamé stresses `σxx = σyy = −λ·10⁻⁴`, `σzz = −(λ + 2μ)·10⁻⁴`.
    #[test]
    fn plane_strain_reads_eps_zz_and_writes_sigma_zz_in_its_dual() {
        let pl = unit_quad(Kinematics::PlaneStrain);
        let (e, nu, sy) = (210_000.0, 0.3, 1e9); // stays elastic
        let mat = material(&pl, e, nu, sy);
        let mut strain =
            SubElementField::new(pl.continuum.fespace().clone(), pl.continuum.strain_reads())
                .unwrap();
        strain.set_uniform("eps_zz", -1e-4).unwrap();
        let out = pl
            .integrate_behavior(&Handle::new(strain), &rest(&pl, &mat), &mat, 0.0)
            .unwrap();
        let comps = pl.behavior_output_components();
        assert_eq!(comps[..4], ["sigma_xx", "sigma_yy", "sigma_zz", "sigma_xy"]);
        assert_eq!(comps.iter().filter(|c| *c == "sigma_zz").count(), 1);
        let (lambda, mu) = crate::models::continuum::elastic::lame(e, nu);
        for g in 0..out.gauss_count() {
            let at = |c: &str| out.value(0, g, c).unwrap();
            assert!((at("sigma_xx") + lambda * 1e-4).abs() < 1e-9);
            assert!((at("sigma_yy") + lambda * 1e-4).abs() < 1e-9);
            assert!((at("sigma_zz") + (lambda + 2.0 * mu) * 1e-4).abs() < 1e-9);
            assert!(at("sigma_xy").abs() < 1e-12);
            assert!((at("eps_zz") + 1e-4).abs() < 1e-18);
        }
    }

    /// Build a uniaxial-strain deformation field `ε_xx = val` (full 3-D tensor
    /// component names) on a `unit_hex`.
    fn uniaxial(pl: &Plasticity, val: f64) -> Handle<SubElementField> {
        let comps: Vec<String> = TENSOR_SUFFIXES.iter().map(|s| format!("eps_{s}")).collect();
        let mut s = SubElementField::new(pl.continuum.fespace().clone(), comps).unwrap();
        s.set_uniform("eps_xx", val).unwrap();
        Handle::new(s)
    }

    /// Internal state round-trips through `prev`: feeding the previous step's
    /// output back changes the result (history dependence) and `p` grows.
    #[test]
    fn state_round_trip_is_history_dependent() {
        let pl = unit_hex();
        let (e, nu, sy) = (210_000.0, 0.3, 250.0);
        let mat = material(&pl, e, nu, sy);
        // First load past yield, from the rest state (reference config A).
        let st1 = pl
            .integrate_behavior(&uniaxial(&pl, 5e-3), &rest(&pl, &mat), &mat, 0.0)
            .unwrap();
        let p1 = st1.value(0, 0, "p").unwrap();
        assert!(p1 > 0.0);

        // Second step: larger ε(B); the state of A is fed via `prev` (the step-1
        // output), *not* merged into the deformation field.
        let prev = Handle::new(st1);
        let st2 = pl
            .integrate_behavior(&uniaxial(&pl, 6e-3), &prev, &mat, 0.0)
            .unwrap();
        // Cumulated plastic strain only grows.
        assert!(st2.value(0, 0, "p").unwrap() >= p1);
    }

    /// Iso-result: on a **proportional** (monotone uniaxial) path, the
    /// incremental montage in N steps — threading `prev` — reproduces the
    /// single-step total-strain integration to round-off. Guards the whole
    /// prev-threading + the elastic predictor.
    #[test]
    fn incremental_matches_single_step_on_proportional_path() {
        let pl = unit_hex();
        let (e, nu, sy) = (210_000.0, 0.3, 250.0);
        let mat = material(&pl, e, nu, sy);
        let eps_final = 1e-2; // well past yield

        // Single step 0 → ε_final.
        let single = pl
            .integrate_behavior(&uniaxial(&pl, eps_final), &rest(&pl, &mat), &mat, 0.0)
            .unwrap();

        // Ten proportional increments, threading `prev` — which starts at the
        // rest state rather than at « nothing yet ».
        let nsteps = 10;
        let mut prev = rest(&pl, &mat);
        for i in 1..=nsteps {
            let val = eps_final * i as f64 / nsteps as f64;
            let out = pl
                .integrate_behavior(&uniaxial(&pl, val), &prev, &mat, 0.0)
                .unwrap();
            prev = Handle::new(out);
        }
        let multi = prev.read();
        for comp in [
            "sigma_xx", "sigma_yy", "sigma_zz", "p", "eps_p_xx", "eps_p_yy",
        ] {
            let a = single.value(0, 0, comp).unwrap();
            let b = multi.value(0, 0, comp).unwrap();
            assert!((a - b).abs() < 1e-9, "{comp}: single={a} multi={b}");
        }
    }

    /// History dependence: after loading past yield, a small **partial** unload
    /// is elastic — `p` does not grow and the stress drops *off* the yield
    /// plateau (`q < σ_y`), following the elastic slope. Impossible without
    /// threaded state: the old bug integrated the unloaded step from zero, so at
    /// a still-past-yield strain it would sit back on the plateau (`q = σ_y`)
    /// with a fresh `p`.
    #[test]
    fn partial_unload_is_elastic_and_leaves_yield_surface() {
        let pl = unit_hex();
        let (e, nu, sy) = (210_000.0, 0.3, 250.0);
        let mat = material(&pl, e, nu, sy);

        // Load well past yield.
        let loaded = Handle::new(
            pl.integrate_behavior(&uniaxial(&pl, 1e-2), &rest(&pl, &mat), &mat, 0.0)
                .unwrap(),
        );
        let p1 = loaded.read().value(0, 0, "p").unwrap();
        assert!(p1 > 0.0);

        // Small unload (still far past yield), threading the loaded state as `prev`.
        let unloaded = pl
            .integrate_behavior(&uniaxial(&pl, 9.9e-3), &loaded, &mat, 0.0)
            .unwrap();
        // Elastic: p unchanged.
        assert!(
            (unloaded.value(0, 0, "p").unwrap() - p1).abs() < 1e-12,
            "p must not grow on elastic unload"
        );
        // Stress has left the yield plateau (q < σ_y) — the history signature.
        let s = [
            unloaded.value(0, 0, "sigma_xx").unwrap(),
            unloaded.value(0, 0, "sigma_yy").unwrap(),
            unloaded.value(0, 0, "sigma_zz").unwrap(),
            unloaded.value(0, 0, "sigma_yz").unwrap(),
            unloaded.value(0, 0, "sigma_xz").unwrap(),
            unloaded.value(0, 0, "sigma_xy").unwrap(),
        ];
        assert!(
            tensor::von_mises_stress(&s) < sy - 1.0,
            "elastic unload must drop below σ_y, got q = {}",
            tensor::von_mises_stress(&s)
        );
    }

    /// The elastic stiffness block is reused from elasticity: symmetric.
    #[test]
    fn stiffness_is_elastic_and_symmetric() {
        let pl = unit_quad(Kinematics::PlaneStrain);
        let mat = material(&pl, 200.0, 0.3, 250.0);
        let blocks = pl.build_stiffness_blocks(&mat).unwrap();
        let k = &blocks[0];
        let support = SubMesh::to_poi1(&pl.continuum.fespace.read().submesh());
        let nodes: Vec<NodeId> = support.read().connectivity().to_vec();
        for &ni in &nodes {
            for &nj in &nodes {
                for a in ["x", "y"] {
                    for b in ["x", "y"] {
                        let lhs = k.get(ni, &format!("f_{a}"), nj, &format!("u_{b}")).unwrap();
                        let rhs = k.get(nj, &format!("f_{b}"), ni, &format!("u_{a}")).unwrap();
                        assert!((lhs - rhs).abs() < 1e-9);
                    }
                }
            }
        }
    }

    #[test]
    fn tensor_index_matches_layout() {
        assert_eq!(tensor_index(0, 0), 0);
        assert_eq!(tensor_index(2, 2), 2);
        assert_eq!(tensor_index(1, 2), 3);
        assert_eq!(tensor_index(0, 1), 5);
        assert_eq!(tensor_index(1, 0), 5);
    }
}
