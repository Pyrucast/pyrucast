//! Scalar and orthotropic **damage** — the physics, for any damage law.
//!
//! Same kinematics and DOFs as [`crate::models::elasticity`], and the **same
//! elastic stiffness** as iteration operator. The constitutive update is a
//! *secant* scalar-damage law: the stress is the elastic (effective) stress
//! scaled by `(1 − D)`, with `D ∈ [0, 1)` a scalar damage built from the
//! equivalent strain.
//!
//! Equivalent strain `ε̃ = √(Σ ⟨ε_I⟩₊²)` (positive parts of the principal
//! strains). Damage grows with the history variable `κ = maxₜ ε̃`, initialised
//! at the threshold `eps_d0`. Two damage branches `D_t` (tension) and `D_c`
//! (compression) are blended by weights `α_t`, `α_c` derived from the
//! tension/compression split of the effective stress:
//!
//! ```text
//! D_t = 1 − eps_d0(1−A_t)/κ − A_t / exp(B_t (κ − eps_d0))
//! D_c = 1 − eps_d0(1−A_c)/κ − A_c / exp(B_c (κ − eps_d0))
//! D   = α_t D_t + α_c D_c            (shear coefficient β fixed to 1)
//! σ   = (1 − D) · D_el : ε
//! ```
//!
//! Material components `E`, `nu`, `eps_d0`, `A_t`, `B_t`, `A_c`, `B_c`. The
//! single internal variable `kappa` comes in as the previous-step state `start`
//! (`κ(A)`, floored at `eps_d0` in the update, so the zero of the rest state is
//! fine) and out as the updated `VAR1`, alongside the scalar `damage`. The
//! effective stress is a function of the current total strain `ε(B)` — damage
//! mechanics has no strain increment; only `κ` is history.
//!
//! The equivalent strain is built from the **principal strains of the full 3-D
//! tensor**, so the 2-D models differ only in how that tensor is reconstructed
//! from the four components `[xx, yy, zz, xy]` they read: plane strain takes the
//! out-of-plane `ε_zz` given (zero from the displacement, minus the thermal
//! dilation), plane stress derives it from the in-plane pair, and
//! **axisymmetric** reads the measured hoop `ε_θθ = u_r/r`.
//!
//! As for plasticity, the Newton loop driving the load increments lives in
//! Python, not in Rust; this module provides the point-wise update only.

pub mod damage_tc;
pub mod mazars;
pub mod sic_sic;

pub mod law;

use crate::error::Result;
use crate::models::continuum::material::MatRead;
use crate::models::continuum::{Continuum, LawKind};
use crate::models::owned_components;
use crate::models::plasticity::law::MAX_INTERNAL_VARS;
use crate::models::tensor::Kinematics;
use crate::models::tensor::{stress_count, voigt_slots, voigt_stress};
use crate::models::ZoneLayout;
use law::DamageLaw;

/// The damage family: the elastic stress, degraded by a damage the law
/// updates from its history.
impl LawKind for DamageLaw {
    fn label(&self) -> &'static str {
        "Damage"
    }

    fn material_components(&self, c: &Continuum) -> Vec<String> {
        owned_components((*self).material_components(c.space_dim()))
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
    fn optional_material_components(&self) -> &'static [&'static str] {
        &["alpha", "rho"]
    }

    /// The reported `damage`, then the law's own history and per-direction
    /// damages.
    fn state_names(&self, _c: &Continuum) -> Vec<String> {
        let mut names = vec!["damage".to_string()];
        names.extend((*self).internal_names());
        names
    }

    /// The law's own internal variables — `κ` for Mazars, one per direction for
    /// a woven composite — read back from what this physics wrote last step.
    fn state_reads(&self, _c: &Continuum) -> Vec<String> {
        (*self).internal_names()
    }

    /// The damage law.
    fn detail(&self, _c: &Continuum) -> String {
        format!(", {self}")
    }

    /// One damage step at a Gauss point. Output layout = stress (Voigt, `v`) +
    /// the reported `damage` + the law's own internal variables.
    fn integrate(
        &self,
        c: &Continuum,
        lay: &ZoneLayout,
        start: &[f64],
        end: &[f64],
        material: &[f64],
        _dt: f64,
        out: &mut [f64],
    ) -> Result<()> {
        let d = c.space_dim();
        let read = MatRead::new(material, &lay.material, &lay.optional_material);
        // `nu` is the second component of every damage contract.
        let eps = read_strain(end, &lay.deformation, d, read.get(1), c.kinematics());
        // Always present: the state at rest is materialized once, before the
        // first step, so no law has to recognise « no state yet » here.
        let mut vars = [0.0_f64; MAX_INTERNAL_VARS];
        let n_vars = lay.state.len();
        for (k, v) in vars[..n_vars].iter_mut().enumerate() {
            *v = start[lay.state[k] as usize];
        }

        let update = self.update(&eps, &vars[..n_vars], &read, d)?;
        let v = stress_count(d);
        for r in 0..v {
            out[r] = voigt_stress(&update.sigma, d, r);
        }
        out[v] = update.damage;
        for (i, value) in update.internal().iter().enumerate() {
            out[v + 1 + i] = *value;
        }
        Ok(())
    }
}

// The constitutive cores live in [`crate::models::damage`]'s submodules, one
// per law — shared helpers (Lamé, the elastic stress, the positive part) in the
// module root below. What remains here is what the family answers to the
// continuum, and the plumbing between the field components and the full-3-D
// strain the laws work in.

// ─── Field <-> array plumbing ────────────────────────────────────────────────

/// The full 3-D strain a damage law sees, from the deformation row.
///
/// Every 2-D kinematics reads the four components `[xx, yy, zz, xy]`; plane
/// stress then replaces the `ε_zz` it was given by the one the in-plane pair
/// implies (there is no law solve here — damage is secant).
fn read_strain(
    deformation: &[f64],
    idx: &[u32],
    space_dim: usize,
    nu: f64,
    kinematics: Kinematics,
) -> [f64; 6] {
    let mut eps = [0.0; 6];
    for (r, &slot) in voigt_slots(space_dim).iter().enumerate() {
        eps[slot] = deformation[idx[r] as usize];
    }
    if space_dim == 2 && kinematics == Kinematics::PlaneStress {
        eps[2] = -nu / (1.0 - nu) * (eps[0] + eps[1]);
    }
    eps
}

// ─── Unit tests ──────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use crate::containers::element_field::SubElementField;
    use crate::models::continuum::Law;
    use crate::models::symmetry::MaterialSymmetry;
    use crate::models::{BehaviorRules, BehaviorSubModel, SubModelKind};
    use crate::ops::element_field::StrainMeasure;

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

    fn unit_quad(kinematics: Kinematics) -> Continuum {
        let coords = Handle::new(Coords::new(2).unwrap());
        let a = Node::create_in(coords.clone(), &[0.0, 0.0]).unwrap();
        let b = Node::create_in(coords.clone(), &[1.0, 0.0]).unwrap();
        let c = Node::create_in(coords.clone(), &[1.0, 1.0]).unwrap();
        let dd = Node::create_in(coords.clone(), &[0.0, 1.0]).unwrap();
        let mut mesh = Mesh::from_submesh(SubMesh::new(coords, ElementType::QUA4));
        mesh.add_cell(&[a.id(), b.id(), c.id(), dd.id()]).unwrap();
        let fes = FiniteElementSpace::lagrange1(&mesh).unwrap();
        Continuum::new(
            fes.get(0).unwrap(),
            kinematics,
            StrainMeasure::Linear,
            MaterialSymmetry::Isotropic,
            Law::Damage(DamageLaw::Mazars),
        )
        .unwrap()
    }

    fn material(mz: &Continuum) -> Handle<SubElementField> {
        let mut mat = SubElementField::new(
            mz.fespace().clone(),
            mazars::MATERIAL.iter().map(|s| s.to_string()).collect(),
        )
        .unwrap();
        mat.set_uniform("E", 30_000.0).unwrap(); // ~ concrete (MPa)
        mat.set_uniform("nu", 0.2).unwrap();
        mat.set_uniform("eps_d0", 1e-4).unwrap();
        mat.set_uniform("A_t", 0.8).unwrap();
        mat.set_uniform("B_t", 20_000.0).unwrap();
        mat.set_uniform("A_c", 1.4).unwrap();
        mat.set_uniform("B_c", 1_900.0).unwrap();
        Handle::new(mat)
    }

    fn strain_field(mz: &Continuum, eps_xx: f64) -> Handle<SubElementField> {
        let mut s = SubElementField::new(mz.fespace().clone(), mz.strain_reads()).unwrap();
        s.set_uniform("eps_xx", eps_xx).unwrap();
        Handle::new(s)
    }

    #[test]
    fn vars_and_material() {
        let mz = unit_quad(Kinematics::PlaneStress);
        assert_eq!(mz.primal_vars(), vec!["u_x", "u_y"]);
        assert_eq!(mz.dual_vars(), vec!["f_x", "f_y"]);
        assert_eq!(mz.material_components(), owned_components(mazars::MATERIAL));
    }

    /// Below the damage threshold the response is elastic: D = 0 and σ_xx is
    /// the linear plane-stress stress.
    #[test]
    fn undamaged_below_threshold() {
        let mz = unit_quad(Kinematics::PlaneStress);
        let mat = material(&mz);
        let eps0 = 1e-5; // < eps_d0 = 1e-4
        let strain = strain_field(&mz, eps0);
        let out = mz
            .integrate_behavior(&rest(&mz, &mat), &strain, &mat, 0.0)
            .unwrap();
        let (e, nu) = (30_000.0, 0.2);
        let c = e / (1.0 - nu * nu);
        for g in 0..out.gauss_count() {
            assert!(out.value(0, g, "damage").unwrap().abs() < 1e-14);
            assert!((out.value(0, g, "sigma_xx").unwrap() - c * eps0).abs() < 1e-6);
        }
    }

    /// Below the threshold, the out-of-plane stress the law writes is that of
    /// the kinematics: `σ_zz = ν(σ_xx + σ_yy)` in plane strain, zero in plane
    /// stress.
    #[test]
    fn undamaged_sigma_zz_follows_the_kinematics() {
        let nu = 0.2;
        for kinematics in [Kinematics::PlaneStrain, Kinematics::PlaneStress] {
            let mz = unit_quad(kinematics);
            let mat = material(&mz);
            let out = mz
                .integrate_behavior(&rest(&mz, &mat), &strain_field(&mz, 1e-5), &mat, 0.0)
                .unwrap();
            for g in 0..out.gauss_count() {
                let at = |c: &str| out.value(0, g, c).unwrap();
                assert!(at("damage").abs() < 1e-14);
                let expect = match kinematics {
                    Kinematics::PlaneStrain => nu * (at("sigma_xx") + at("sigma_yy")),
                    _ => 0.0,
                };
                assert!(
                    (at("sigma_zz") - expect).abs() < 1e-12,
                    "{kinematics:?}: σ_zz = {} ≠ {expect}",
                    at("sigma_zz")
                );
            }
        }
    }

    /// Above the threshold in tension, damage develops (0 < D < 1) and the
    /// stress is reduced below the elastic prediction.
    #[test]
    fn damages_in_tension() {
        let mz = unit_quad(Kinematics::PlaneStress);
        let mat = material(&mz);
        let eps0 = 5e-4; // > eps_d0
        let strain = strain_field(&mz, eps0);
        let out = mz
            .integrate_behavior(&rest(&mz, &mat), &strain, &mat, 0.0)
            .unwrap();
        let (e, nu) = (30_000.0, 0.2);
        let c = e / (1.0 - nu * nu);
        for g in 0..out.gauss_count() {
            let d = out.value(0, g, "damage").unwrap();
            assert!(d > 0.0 && d < 1.0, "D = {d}");
            // Damaged stress strictly below the elastic prediction.
            assert!(out.value(0, g, "sigma_xx").unwrap() < c * eps0);
            assert!(out.value(0, g, "kappa").unwrap() >= eps0 - 1e-12);
        }
    }

    /// History variable κ is monotone: unloading to a smaller strain does not
    /// reduce κ, and does not heal damage.
    #[test]
    fn kappa_is_monotone() {
        let mz = unit_quad(Kinematics::PlaneStress);
        let mat = material(&mz);
        // Load to 5e-4.
        let s1 = strain_field(&mz, 5e-4);
        let st1 = mz
            .integrate_behavior(&rest(&mz, &mat), &s1, &mat, 0.0)
            .unwrap();
        let k1 = st1.value(0, 0, "kappa").unwrap();
        let d1 = st1.value(0, 0, "damage").unwrap();

        // Unload to 2e-4, feeding the step-1 state (κ) via `start`.
        let start = Handle::new(st1);
        let s2 = strain_field(&mz, 2e-4);
        let st2 = mz.integrate_behavior(&start, &s2, &mat, 0.0).unwrap();
        assert!((st2.value(0, 0, "kappa").unwrap() - k1).abs() < 1e-12);
        // Damage unchanged on unloading (same κ).
        assert!((st2.value(0, 0, "damage").unwrap() - d1).abs() < 1e-9);
    }

    /// Solid 3-D uniaxial tension also triggers tensile damage.
    #[test]
    fn solid_3d_damages() {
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
        let mz = Continuum::new(
            fes.get(0).unwrap(),
            Kinematics::Full3D,
            StrainMeasure::Linear,
            MaterialSymmetry::Isotropic,
            Law::Damage(DamageLaw::Mazars),
        )
        .unwrap();
        let mat = material(&mz);
        let mut s = SubElementField::new(
            mz.fespace().clone(),
            ["xx", "yy", "zz", "yz", "xz", "xy"]
                .iter()
                .map(|x| format!("eps_{x}"))
                .collect(),
        )
        .unwrap();
        s.set_uniform("eps_xx", 5e-4).unwrap();
        let s = Handle::new(s);
        let out = mz
            .integrate_behavior(&rest(&mz, &mat), &s, &mat, 0.0)
            .unwrap();
        for g in 0..out.gauss_count() {
            assert!(out.value(0, g, "damage").unwrap() > 0.0);
        }
    }
}
