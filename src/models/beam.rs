//! What the two beam theories share: the **configuration**, and the exact
//! Timoshenko bending block.
//!
//! ## The configuration is read, not chosen
//!
//! A beam is in one of three configurations — pure bending, plane frame, space
//! frame — and which one is settled by the dimension of the mesh it lives on.
//! It is no argument: one that can hold exactly one value carries no
//! information, it only offers a way to contradict oneself.
//!
//! Everything that distinguishes the three follows from the dimension, and none
//! of it is a choice:
//!
//! | `Coords` | DOFs per node | gains |
//! |---|---|---|
//! | 1-D | `w`, `theta` | nothing — pure bending |
//! | 2-D | `u_x, u_y, r_z` | the axial term, and a rotation to the global axes |
//! | 3-D | six | the axial, the torsion, and bending about **two** axes |
//!
//! The material and the section forces differ between the *theories*, not the
//! configurations: [`Beam`] declares them by its `shear` — without shear, it
//! asks for no `A_s` and reports no shear force.
//!
//! ## One physics, two theories
//!
//! Euler-Bernoulli is Timoshenko without shear: plane sections stay plane, and
//! **normal** to the deflected axis, so the section rotation is the slope and
//! no transverse shear exists. [`Beam`] is the exact Timoshenko element, and
//! its `shear` says whether the section deforms in shear:
//!
//! | | `shear = false` (Bernoulli) | `shear = true` (Timoshenko) |
//! |---|---|---|
//! | interpolation | `HERMITE3` | `MODEL_EMBEDDED` |
//! | material 1-D | `E, I` | `E, I, G, A_s` |
//! | material 2-D | `E, A, I` | `E, A, I, G, A_s` |
//! | material 3-D | `E, A, I_y, I_z, J, G` | `+ A_sy, A_sz` |
//! | section forces | `M` / `N, M` / `N, M_y, M_z, T` | `+ V` (`V_y, V_z` in 3-D) and `Φ` |
//!
//! Bernoulli is **not** a Timoshenko element reached by a huge shear area —
//! it does not need to be: the kernels are closed in `Φ`, and as `G·A_s`
//! grows the exact element converges to the Bernoulli matrix term by term,
//! without locking from either side (`a_stiff_shear_converges_to_the_shear_free_matrix`
//! measures the convergence). The separate theory buys what a huge area cannot:
//! no shear constants to declare (in 3-D `G` stays, for the torsion), and the
//! tabulated Hermite basis instead of the material-dependent `MODEL_EMBEDDED`
//! one. Without shear, the kernels receive no shear compliance at all (`None`),
//! and `Φ = 0` exactly.
//!
//! The interpolation says how the beam interpolates; its own kernels, closed
//! forms, read no basis. `HERMITE3` carries the cubic Hermite basis, the exact
//! interpolation when `Φ = 0`. With shear the interpolation depends on the
//! material through `Φ`, so no space can tabulate it, and the space declares
//! `MODEL_EMBEDDED`. The generic operators — a gradient, the integral of a nodal
//! field — take one value per node and refuse both
//! ([`require_nodal_basis`](crate::models::kernel::require_nodal_basis)).
//!
//! A distributed load, on the other hand, is weighted by the beam's own shape
//! functions, with and without shear: [`BeamFlux`](crate::models::flux::BeamFlux)
//! gives the forces `qL/2` **and** the moments `±qL²/12`.
//!
//! ## The bending block
//!
//! [`bending_4x4`] is the **exact** Timoshenko element: the closed form of the
//! solution of the two coupled second-order equations on a span free of
//! distributed load. Its shape functions are cubic in the deflection and
//! quadratic in the rotation, and they carry the material through
//!
//! ```text
//! Φ = 12·E·I / (G·A_s·L²)
//! ```
//!
//! — the ratio of bending to shear compliance. `Φ → 0` (a slender member, or an
//! infinite shear stiffness) recovers the Euler-Bernoulli matrix exactly, which
//! is the sense in which Bernoulli is the shear-free limit of this element.
//!
//! That `Φ` is why the basis cannot be tabulated by a finite-element space: it
//! depends on the **material**, not only on the reference element. The space
//! therefore declares
//! [`ModelEmbedded`](crate::atoms::Interpolation::ModelEmbedded) — the
//! formulation owns its interpolation — and this file is where it is owned.

use crate::atoms::ElementType;
use crate::containers::element_field::SubElementField;
use crate::containers::field::ABSENT_COMPONENT;
use crate::containers::finite_element_space::SubFiniteElementSpace;
use crate::containers::model::SubModel;
use crate::error::{PyrucastError, Result};
use crate::handle::Handle;
use crate::models::{
    frame, frame3d, owned_components, BehaviorRules, BehaviorSubModel, CellGeom, ElementLayout,
    KernelCell, MatrixKind, Physics, StrainOperator, SubModelKind, ZoneLayout,
};
use serde::{Deserialize, Serialize};

/// Which configuration a beam is in — the kinematics, not the theory.
///
/// ```
/// # use pyrucast::models::beam::{self, BeamModel};
/// // The configuration is **read off the geometry**: the dimension of the
/// // space decides the number of DOFs per node.
/// assert_eq!(BeamModel::Planar1d.dofs_per_node(), 2); // deflection, rotation
/// assert_eq!(BeamModel::Frame2d.dofs_per_node(), 3);
/// assert_eq!(BeamModel::Frame3d.dofs_per_node(), 6);
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum BeamModel {
    /// Pure bending in a 1-D configuration: deflection and section rotation.
    Planar1d,
    /// Plane frame: axial + bending, rotated to the global axes.
    Frame2d,
    /// Space frame: axial, torsion and bending about two principal axes.
    Frame3d,
}

impl BeamModel {
    /// The configuration, **read from the geometry**.
    ///
    /// ```
    /// # use pyrucast::models::beam::{self, BeamModel};
    /// assert_eq!(BeamModel::from_space_dim(2)?, BeamModel::Frame2d);
    /// assert!(BeamModel::from_space_dim(4).is_err());
    /// # Ok::<(), pyrucast::PyrucastError>(())
    /// ```
    pub fn from_space_dim(space_dim: usize) -> Result<Self> {
        match space_dim {
            1 => Ok(Self::Planar1d),
            2 => Ok(Self::Frame2d),
            3 => Ok(Self::Frame3d),
            d => Err(PyrucastError::Message(format!(
                "a beam lives in a 1-, 2- or 3-D configuration, got {d}-D"
            ))),
        }
    }

    /// The lowercase name of the configuration — for messages and rendering.
    ///
    /// ```
    /// # use pyrucast::models::beam::{self, BeamModel};
    /// assert_eq!(BeamModel::Frame3d.name(), "frame_3d");
    /// ```
    pub fn name(self) -> &'static str {
        match self {
            Self::Planar1d => "planar_1d",
            Self::Frame2d => "frame_2d",
            Self::Frame3d => "frame_3d",
        }
    }

    /// Primal DOF names, per node.
    ///
    /// ```
    /// # use pyrucast::models::beam::{self, BeamModel};
    /// // A planar beam carries deflection and rotation; a spatial frame adds
    /// // the axial, the torsion and the second bending.
    /// assert_eq!(BeamModel::Planar1d.primal().len(), 2);
    /// assert_eq!(BeamModel::Frame3d.primal().len(), 6);
    /// ```
    pub fn primal(self) -> &'static [&'static str] {
        match self {
            Self::Planar1d => &["w", "theta"],
            Self::Frame2d => &["u_x", "u_y", "r_z"],
            Self::Frame3d => &["u_x", "u_y", "u_z", "r_x", "r_y", "r_z"],
        }
    }

    /// Dual DOF names, per node.
    ///
    /// ```
    /// # use pyrucast::models::beam::{self, BeamModel};
    /// // As many duals as primals, paired **by position**.
    /// assert_eq!(BeamModel::Frame2d.dual().len(), BeamModel::Frame2d.primal().len());
    /// ```
    pub fn dual(self) -> &'static [&'static str] {
        match self {
            Self::Planar1d => &["f_w", "m_theta"],
            Self::Frame2d => &["f_x", "f_y", "m_z"],
            Self::Frame3d => &["f_x", "f_y", "f_z", "m_x", "m_y", "m_z"],
        }
    }

    /// The **generalised strains** the configuration carries, in the order the
    /// deformation operator writes them and the section forces are conjugate to.
    ///
    /// A pure-bending beam has no direction to stretch along; a space frame
    /// bends about two axes and twists about the third. The list is the row
    /// order of [`b_into`].
    ///
    /// ```
    /// # use pyrucast::models::beam::{self, BeamModel};
    /// assert_eq!(BeamModel::Planar1d.strains(), &["kappa", "gamma"]);
    /// // The section forces are **paired with them by position**: the theory
    /// // that has no shear simply stops earlier.
    /// assert_eq!(BeamModel::Frame2d.strains()[0], "eps");
    /// assert_eq!(BeamModel::Frame3d.strains().len(), 6);
    /// ```
    pub fn strains(self) -> &'static [&'static str] {
        match self {
            Self::Planar1d => &["kappa", "gamma"],
            Self::Frame2d => &["eps", "kappa", "gamma"],
            Self::Frame3d => &["eps", "kappa_y", "kappa_z", "torsion", "gamma_y", "gamma_z"],
        }
    }

    /// Degrees of freedom per node — the side of the element matrix is twice it.
    ///
    /// ```
    /// # use pyrucast::models::beam::{self, BeamModel};
    /// assert_eq!(BeamModel::Frame3d.dofs_per_node(), BeamModel::Frame3d.primal().len());
    /// ```
    pub fn dofs_per_node(self) -> usize {
        self.primal().len()
    }
}

impl std::fmt::Display for BeamModel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}

/// The exact Timoshenko bending stiffness over `[w_A, θ_A, w_B, θ_B]`.
///
/// `gas` is `G·A_s`; passing `None` drops the shear compliance entirely
/// (`Φ = 0`) and returns the Euler-Bernoulli matrix — used by the beam whose
/// theory has no shear, so that the two share one derivation instead of two.
///
/// ```
/// # use pyrucast::models::beam::{self, BeamModel};
/// // `gas = None` removes the shear flexibility and gives back the
/// // Euler-Bernoulli matrix — a single derivation for both theories. Its
/// // classic terms: 12EI/L³ and 4EI/L.
/// let k = beam::bending_4x4(2.0, None, 1.0);
/// assert!((k[0][0] - 24.0).abs() < 1e-9);
/// assert!((k[1][1] - 8.0).abs() < 1e-9);
/// // It is singular: a **whole-body translation** — the DOFs being
/// // [w_A, θ_A, w_B, θ_B], the mode (1, 0, 1, 0) — generates no force.
/// assert!((k[0][0] + k[0][2]).abs() < 1e-9);
/// // With shear, it softens.
/// assert!(beam::bending_4x4(2.0, Some(1.0), 1.0)[0][0] < k[0][0]);
/// ```
pub fn bending_4x4(ei: f64, gas: Option<f64>, l: f64) -> [[f64; 4]; 4] {
    // `Φ` is the ratio of bending to shear compliance.
    let phi = phi(ei, gas, l);
    let c = ei / (l * l * l * (1.0 + phi));
    let (l2, k1, k2) = (l * l, 12.0 * c, 6.0 * l * c);
    let k3 = (4.0 + phi) * l2 * c;
    let k4 = (2.0 - phi) * l2 * c;
    [
        [k1, k2, -k1, k2],
        [k2, k3, -k2, k4],
        [-k1, -k2, k1, -k2],
        [k2, k4, -k2, k3],
    ]
}

// ─── The consistent mass ────────────────────────────────────────────────────

/// The **shape functions** of the exact element, at `ξ = x/L ∈ [0, 1]`.
///
/// Returned as `(N_w, N_θ)`: the deflection interpolation and the *independent*
/// rotation interpolation, both over `[w_A, θ_A, w_B, θ_B]`. They are cubic and
/// quadratic respectively, and both carry `Φ`.
///
/// At `Φ = 0` they collapse to the Hermite cubics and to their own derivative —
/// `θ = w'`, which is Euler-Bernoulli. A test asserts exactly that, so the two
/// theories stay one derivation apart here as well.
fn shape_functions(phi: f64, l: f64, xi: f64) -> ([f64; 4], [f64; 4]) {
    let (x2, x3) = (xi * xi, xi * xi * xi);
    let d = 1.0 / (1.0 + phi);
    let n_w = [
        d * (2.0 * x3 - 3.0 * x2 - phi * xi + 1.0 + phi),
        d * l * (x3 - (2.0 + phi / 2.0) * x2 + (1.0 + phi / 2.0) * xi),
        d * (-2.0 * x3 + 3.0 * x2 + phi * xi),
        d * l * (x3 - (1.0 - phi / 2.0) * x2 - (phi / 2.0) * xi),
    ];
    let n_t = [
        d * (6.0 / l) * (x2 - xi),
        d * (3.0 * x2 - (4.0 + phi) * xi + 1.0 + phi),
        d * (6.0 / l) * (xi - x2),
        d * (3.0 * x2 - (2.0 - phi) * xi),
    ];
    (n_w, n_t)
}

/// Four-point Gauss-Legendre on `[0, 1]` — exact to degree 7, where the mass
/// integrand reaches 6.
const GAUSS_01: [(f64, f64); 4] = [
    (0.069_431_844_202_973_71, 0.173_927_422_568_726_9),
    (0.330_009_478_207_571_9, 0.326_072_577_431_273_1),
    (0.669_990_521_792_428_1, 0.326_072_577_431_273_1),
    (0.930_568_155_797_026_3, 0.173_927_422_568_726_9),
];

/// The **consistent mass** of the exact beam element, over
/// `[w_A, θ_A, w_B, θ_B]`:
///
/// ```text
/// M = ∫ ρA · N_wᵀ N_w dx  +  ∫ ρI · N_θᵀ N_θ dx
/// ```
///
/// the second term being the **rotary inertia** of the section.
///
/// It is *integrated* from the element's own shape functions rather than
/// transcribed from the published table of `Φ`-polynomials. That table is
/// correct, but a coefficient mistyped out of twenty would produce a plausible,
/// symmetric, positive-definite matrix describing a different beam. Integrating
/// cannot be mistyped: the shape functions are the same ones the stiffness
/// uses, and four Gauss points make the quadrature exact.
///
/// `gas = None` drops the shear compliance (`Φ = 0`) and yields the classical
/// Euler-Bernoulli consistent mass.
///
/// ```
/// # use pyrucast::models::beam::{self, BeamModel};
/// // Integrated with the **same** shape functions as the stiffness, at four
/// // Gauss points: the quadrature is exact and nothing is transcribed by
/// // hand.
/// let m = beam::mass_4x4(3.0, 0.0, 1.0, None, 2.0);
/// // The sum of the translation terms gives back the total mass ρA·L.
/// let mass: f64 = [0usize, 2].iter()
///     .flat_map(|&i| [0usize, 2].iter().map(move |&j| (i, j)))
///     .map(|(i, j)| m[i][j]).sum();
/// assert!((mass - 6.0).abs() < 1e-9);
/// ```
pub fn mass_4x4(rho_a: f64, rho_i: f64, ei: f64, gas: Option<f64>, l: f64) -> [[f64; 4]; 4] {
    let phi = phi(ei, gas, l);
    let mut m = [[0.0_f64; 4]; 4];
    for (xi, w) in GAUSS_01 {
        let (n_w, n_t) = shape_functions(phi, l, xi);
        let dx = w * l; // dx = L dξ
        for a in 0..4 {
            for b in 0..4 {
                m[a][b] += (rho_a * n_w[a] * n_w[b] + rho_i * n_t[a] * n_t[b]) * dx;
            }
        }
    }
    m
}

// ─── Section strains, from the element's own interpolation ──────────────────

/// The generalised strains of the exact element at `ξ = x/L ∈ [0, 1]`, over
/// `[w_A, θ_A, w_B, θ_B]`: the **curvature** `κ = θ'` and the **shear strain**
/// `γ = w' − θ`.
///
/// Both come from the same shape functions the stiffness and mass use, so the
/// three describe one element. Each carries the shape an unloaded span gives
/// it:
///
/// - `κ` is **linear** in `ξ` — the moment varies along an unloaded span, as
///   `M' = V` requires;
/// - `γ` is **constant**, and equals `−Φ/(L(1+Φ))` per unit of the first degree
///   of freedom: an unloaded span carries a constant shear force, which is
///   `V' = 0`.
///
/// Both depend on the material through `Φ`, which is why computing the
/// strains requires the material to be read.
///
/// ```
/// # use pyrucast::models::beam::{self, BeamModel};
/// // A whole-body rotation strains nothing: neither curvature nor distortion.
/// let (k, g) = beam::section_strains(0.0, 2.0, &[0.0, 0.5, 1.0, 0.5], 0.5);
/// assert!(k.abs() < 1e-12 && g.abs() < 1e-12);
/// // The distortion γ is **constant** along the span — a constant shear force
/// // on an unloaded span.
/// let d = [0.0, 0.0, 1.0, 0.0];
/// let a = beam::section_strains(0.5, 2.0, &d, 0.1).1;
/// let b = beam::section_strains(0.5, 2.0, &d, 0.9).1;
/// assert!((a - b).abs() < 1e-12);
/// // The curvature, on the other hand, varies: that is what `M' = V` demands.
/// assert!((beam::section_strains(0.5, 2.0, &d, 0.1).0
///          - beam::section_strains(0.5, 2.0, &d, 0.9).0).abs() > 1e-9);
/// ```
pub fn section_strains(phi: f64, l: f64, d: &[f64; 4], xi: f64) -> (f64, f64) {
    let b = bending_b(phi, l, xi);
    (
        (0..4).map(|i| b[0][i] * d[i]).sum(),
        (0..4).map(|i| b[1][i] * d[i]).sum(),
    )
}

/// The bending block's **strain-displacement matrix** at `ξ = x/L ∈ [0, 1]`,
/// over `[w_A, θ_A, w_B, θ_B]`: the curvature row `κ = θ'` and the shear row
/// `γ = w' − θ`.
///
/// It is what [`section_strains`] applies to a displacement — the strains *are*
/// `B · d`. Naming `B` is what lets the internal forces exist: `∫ Bᵀ σ` is the
/// transpose of this very operator, not a second derivation to keep in step
/// with it.
///
/// ```
/// # use pyrucast::models::beam::{self, BeamModel};
/// // The strains are `B · d`: either writing is the same as the other, and
/// // this is the one the transpose calls for.
/// let d = [0.1, -0.2, 0.5, 0.3];
/// let b = beam::bending_b(0.7, 2.0, 0.3);
/// let (kappa, gamma) = beam::section_strains(0.7, 2.0, &d, 0.3);
/// assert!(((0..4).map(|i| b[0][i] * d[i]).sum::<f64>() - kappa).abs() < 1e-15);
/// assert!(((0..4).map(|i| b[1][i] * d[i]).sum::<f64>() - gamma).abs() < 1e-15);
/// // Without shear flexibility the distortion row is **zero**, which is the
/// // very statement of Euler-Bernoulli.
/// assert!(beam::bending_b(0.0, 2.0, 0.3)[1].iter().all(|v| v.abs() < 1e-15));
/// ```
pub fn bending_b(phi: f64, l: f64, xi: f64) -> [[f64; 4]; 2] {
    // The same 1/(1+Φ) the shape functions carry.
    let d = 1.0 / (1.0 + phi);
    // ∂N_θ/∂ξ — the curvature is its physical derivative, `κ = (1/L)·∂N_θ/∂ξ`.
    let dn_t = [
        d * (6.0 / l) * (2.0 * xi - 1.0),
        d * (6.0 * xi - (4.0 + phi)),
        d * (6.0 / l) * (1.0 - 2.0 * xi),
        d * (6.0 * xi - (2.0 - phi)),
    ];
    // ∂N_w/∂ξ, for `γ = (1/L)·∂N_w/∂ξ − N_θ`.
    let x2 = xi * xi;
    let dn_w = [
        d * (6.0 * x2 - 6.0 * xi - phi),
        d * l * (3.0 * x2 - (4.0 + phi) * xi + 1.0 + phi / 2.0),
        d * (-6.0 * x2 + 6.0 * xi + phi),
        d * l * (3.0 * x2 - (2.0 - phi) * xi - phi / 2.0),
    ];
    let (_, n_t) = shape_functions(phi, l, xi);
    let mut b = [[0.0_f64; 4]; 2];
    for i in 0..4 {
        b[0][i] = dn_t[i] / l;
        b[1][i] = dn_w[i] / l - n_t[i];
    }
    b
}

/// `Φ = 12EI/(G·A_s·L²)`, the ratio the whole element hangs on. `gas = None`
/// means no shear compliance — and it is the **only** way to get `Φ = 0`:
/// a non-positive `gas` is refused where the material is read (the `shear_gas`
/// guard), and computed as written here it would answer with an infinity, not
/// with the no-shear value.
///
/// ```
/// # use pyrucast::models::beam::{self, BeamModel};
/// // Φ = 12EI/(G·A_s·L²), the ratio the whole element depends on.
/// assert_eq!(beam::phi(1.0, None, 2.0), 0.0); // no shear flexibility
/// assert!((beam::phi(1.0, Some(3.0), 2.0) - 1.0).abs() < 1e-12);
/// // It fades as the beam lengthens: the thin theory is the limit.
/// assert!(beam::phi(1.0, Some(3.0), 100.0) < 1e-3);
/// // Only `None` gives zero: a zero area computes as written.
/// assert!(beam::phi(1.0, Some(0.0), 2.0).is_infinite());
/// ```
pub fn phi(ei: f64, gas: Option<f64>, l: f64) -> f64 {
    match gas {
        Some(g) => 12.0 * ei / (g * l * l),
        None => 0.0,
    }
}

/// The shear stiffness `G·A_s` of one bending plane, read from the material.
/// Non-positive is refused and named: `Φ = 12EI/(G·A_s·L²)` then blows up, and
/// a zero area read as « no shear » would give the *opposite* physics — an
/// absent `A_s` (`None`) is the only way to say « no shear ».
pub(crate) fn shear_gas(g: f64, a_s: f64, a_s_name: &str, label: &str) -> Result<f64> {
    let gas = g * a_s;
    if gas <= 0.0 {
        return Err(PyrucastError::Message(format!(
            "{label}: the shear stiffness `G·{a_s_name}` must be positive, got {gas} \
             (G = {g}, {a_s_name} = {a_s}) — a beam without shear declares no \
             `{a_s_name}` at all"
        )));
    }
    Ok(gas)
}

// ─── The strain-displacement matrix ─────────────────────────────────────────

/// A beam's generalised strain-displacement matrix, on the stack.
///
/// Rows are the configuration's generalised strains, in the order
/// [`BeamModel::strains`] names them; columns are the two nodes' **global**
/// degrees of freedom, node-major and variable-minor — the order every element
/// matrix of this crate uses. Six by twelve is the space frame's size, and the
/// two narrower configurations fill the leading block: one buffer serves the
/// three, and none of them allocates.
///
/// ```
/// # use pyrucast::models::beam::{self, BeamModel};
/// // Six rows by twelve columns: the size of the spatial frame, the one that
/// // contains the other two.
/// let b: beam::BeamB = [[0.0; 12]; 6];
/// assert_eq!(b.len(), BeamModel::Frame3d.strains().len());
/// assert_eq!(b[0].len(), 2 * BeamModel::Frame3d.dofs_per_node());
/// ```
pub type BeamB = [[f64; 12]; 6];

/// The generalised strain-displacement matrix `B` of one beam element at
/// `ξ = x/L ∈ [0, 1]`: the strains are `B · d`, `d` being the two nodes' global
/// degrees of freedom.
///
/// `phi` carries the shear ratio of each bending plane — one in a 1-D or 2-D
/// configuration, two in 3-D (`x'-y'` first, then `x'-z'`); a theory with no
/// shear compliance passes zeros, and its shear rows come back zero with them.
/// The `[0, 1]` parametrisation is the beam's own, not the `SEG2` reference's.
///
/// Every entry of the `strains × 2·dofs_per_node` block is written, so a
/// caller's buffer needs no clearing between Gauss points; nothing outside that
/// block is touched.
///
/// One matrix serves both directions of the beam: the deformation operator
/// applies it to a displacement, the internal forces integrate its transpose
/// against the section forces — a single derivation read forwards and
/// backwards.
///
/// ```
/// # use pyrucast::models::beam::{self, BeamModel};
/// // `B · d` **is** what `section_strains` computes: the 1-D configuration is
/// // nothing but the bending block.
/// let mut b: beam::BeamB = [[0.0; 12]; 6];
/// beam::b_into(BeamModel::Planar1d, &[0.0], &[2.0], [0.8, 0.0], 0.3, &mut b);
/// let d = [0.1, -0.2, 0.5, 0.3];
/// let (kappa, _) = beam::section_strains(0.8, 2.0, &d, 0.3);
/// assert!(((0..4).map(|i| b[0][i] * d[i]).sum::<f64>() - kappa).abs() < 1e-15);
/// // A **rigid-body** motion strains nothing: the planar frame translated as
/// // a block neither stretches, bends nor distorts.
/// beam::b_into(BeamModel::Frame2d, &[0.0, 0.0], &[3.0, 4.0], [0.5, 0.0], 0.4, &mut b);
/// let t = [1.0, 2.0, 0.0, 1.0, 2.0, 0.0];
/// for row in &b[..3] {
///     assert!((0..6).map(|i| row[i] * t[i]).sum::<f64>().abs() < 1e-12);
/// }
/// ```
pub fn b_into(model: BeamModel, xa: &[f64], xb: &[f64], phi: [f64; 2], xi: f64, b: &mut BeamB) {
    match model {
        // No local frame to build and no axial term: the axis *is* the mesh,
        // and a pure-bending beam has no direction to stretch along.
        BeamModel::Planar1d => {
            let l = (xb[0] - xa[0]).abs();
            let bb = bending_b(phi[0], l, xi);
            b[0][..4].copy_from_slice(&bb[0]);
            b[1][..4].copy_from_slice(&bb[1]);
        }
        BeamModel::Frame2d => {
            let (dx, dy) = (xb[0] - xa[0], xb[1] - xa[1]);
            let l = (dx * dx + dy * dy).sqrt();
            let (c, s) = (dx / l, dy / l);
            // ε = (u'_B − u'_A)/L, the axial displacement being the global pair
            // projected on the axis. It stays element-constant, and correctly
            // so: the axial field of a bar really is linear.
            b[0][..6].copy_from_slice(&[-c / l, -s / l, 0.0, c / l, s / l, 0.0]);
            // The bending block reads the transverse deflection — the global
            // pair projected on the normal — and the rotation, which is frame
            // invariant in 2-D.
            let bb = bending_b(phi[0], l, xi);
            for (row, out) in bb.iter().zip(b[1..3].iter_mut()) {
                out[..6].copy_from_slice(&[
                    -s * row[0],
                    c * row[0],
                    row[1],
                    -s * row[2],
                    c * row[2],
                    row[3],
                ]);
            }
        }
        BeamModel::Frame3d => {
            let d = [xb[0] - xa[0], xb[1] - xa[1], xb[2] - xa[2]];
            let l = norm(d);
            let r = local_axes(d); // rows: x', y', z' in global coordinates
                                   // ε = u'_,x and the torsion θx'_,x — the axis row of the triad,
                                   // differenced over the span. Both stay element-constant, their
                                   // fields being genuinely linear.
            for j in 0..3 {
                let axis = r[0][j] / l;
                (b[0][j], b[0][3 + j], b[0][6 + j], b[0][9 + j]) = (-axis, 0.0, axis, 0.0);
                (b[3][j], b[3][3 + j], b[3][6 + j], b[3][9 + j]) = (0.0, -axis, 0.0, axis);
            }
            // x'-y' plane: the deflection v' is the y' row on the translations,
            // the rotation θz' the z' row on the rotations — the pair maps
            // straight onto the (w, θ) of the shared block, giving `κ_z` and
            // `γ_y`.
            let bxy = bending_b(phi[0], l, xi);
            plane_rows(&bxy[0], &r[1], &r[2], 1.0, &mut b[2]);
            plane_rows(&bxy[1], &r[1], &r[2], 1.0, &mut b[4]);
            // x'-z' plane: the rotation's sign is opposite — a positive θy'
            // bends towards −z — so it is fed negated. The curvature comes back
            // negated with it; the shear does not, `γ_z = w'_,x + θy'` being
            // exactly what the flip produces.
            let bxz = bending_b(phi[1], l, xi);
            plane_rows(&bxz[0], &r[2], &r[1], -1.0, &mut b[1]);
            for v in b[1].iter_mut() {
                *v = -*v;
            }
            plane_rows(&bxz[1], &r[2], &r[1], -1.0, &mut b[5]);
        }
    }
}

/// One row of a bending block, scattered onto the twelve global degrees of
/// freedom of a space frame: its `[w_A, θ_A, w_B, θ_B]` are the triad row
/// `deflection` on each node's translation triple, and `rotation` — taken with
/// `sign` — on each rotation triple.
fn plane_rows(
    row: &[f64; 4],
    deflection: &[f64; 3],
    rotation: &[f64; 3],
    sign: f64,
    out: &mut [f64; 12],
) {
    for j in 0..3 {
        out[j] = row[0] * deflection[j];
        out[3 + j] = row[1] * sign * rotation[j];
        out[6 + j] = row[2] * deflection[j];
        out[9 + j] = row[3] * sign * rotation[j];
    }
}

/// The nodal forces of a load `q` at one point, `fe += Nᵀ q`, at
/// `ξ = x/L ∈ [0, 1]`.
///
/// `q` follows [`BeamModel::dual`], in the **global** axes, and only its
/// leading `dofs_per_node` entries are read; `fe` holds the two nodes' forces,
/// node-major and variable-minor. `N` is what the stiffness and the mass
/// interpolate with: [`shape_functions`] in each bending plane, linear along
/// the axis and in torsion. `phi` and the signs of the two planes are those of
/// [`b_into`].
pub(crate) fn load_into(
    model: BeamModel,
    xa: &[f64],
    xb: &[f64],
    phi: [f64; 2],
    xi: f64,
    q: &[f64; 6],
    fe: &mut [f64],
) {
    // One bending plane, over `[w_A, θ_A, w_B, θ_B]`: a transverse force
    // weighted by the deflection, a couple weighted by the rotation.
    let plane = |phi: f64, l: f64, force: f64, couple: f64| -> [f64; 4] {
        let (n_w, n_t) = shape_functions(phi, l, xi);
        std::array::from_fn(|i| n_w[i] * force + n_t[i] * couple)
    };
    let linear = [1.0 - xi, xi];
    match model {
        BeamModel::Planar1d => {
            let row = plane(phi[0], (xb[0] - xa[0]).abs(), q[0], q[1]);
            for (out, v) in fe.iter_mut().zip(row) {
                *out += v;
            }
        }
        BeamModel::Frame2d => {
            let (dx, dy) = (xb[0] - xa[0], xb[1] - xa[1]);
            let l = (dx * dx + dy * dy).sqrt();
            let (c, s) = (dx / l, dy / l);
            let axial = c * q[0] + s * q[1];
            let row = plane(phi[0], l, c * q[1] - s * q[0], q[2]);
            for (a, n) in linear.into_iter().enumerate() {
                fe[3 * a] += c * n * axial - s * row[2 * a];
                fe[3 * a + 1] += s * n * axial + c * row[2 * a];
                fe[3 * a + 2] += row[2 * a + 1];
            }
        }
        BeamModel::Frame3d => {
            let d = [xb[0] - xa[0], xb[1] - xa[1], xb[2] - xa[2]];
            let l = norm(d);
            let r = local_axes(d);
            let force = r.map(|axis| (0..3).map(|j| axis[j] * q[j]).sum::<f64>());
            let couple = r.map(|axis| (0..3).map(|j| axis[j] * q[3 + j]).sum::<f64>());
            // The rotation of the x'-z' plane is `−θy'`, and so is the couple
            // it works with.
            let (mut xy, mut xz) = ([0.0_f64; 12], [0.0_f64; 12]);
            plane_rows(
                &plane(phi[0], l, force[1], couple[2]),
                &r[1],
                &r[2],
                1.0,
                &mut xy,
            );
            plane_rows(
                &plane(phi[1], l, force[2], -couple[1]),
                &r[2],
                &r[1],
                -1.0,
                &mut xz,
            );
            for (out, (v, w)) in fe.iter_mut().zip(xy.into_iter().zip(xz)) {
                *out += v + w;
            }
            for (a, n) in linear.into_iter().enumerate() {
                for j in 0..3 {
                    fe[6 * a + j] += n * force[0] * r[0][j];
                    fe[6 * a + 3 + j] += n * couple[0] * r[0][j];
                }
            }
        }
    }
}

/// Internal forces of one beam cell, `f += Σ_g Bᵀ σ |J| w` — the transpose of
/// [`b_into`], integrated against the section forces.
///
/// `forces` gives, in the [`BeamModel::strains`] order, where each section force
/// sits in the state row. It may be **short**: the strains a theory conjugates a
/// force with are the leading ones, so a theory that reports no shear force
/// simply stops before the shear rows, and those rows then weigh nothing.
/// `shear` gives where the shear ratios `Φ` sit — empty where the theory has no
/// shear compliance, one entry per bending plane otherwise.
///
/// No validation and no allocation: this runs at every Gauss point of every
/// cell, and the caller resolved the layout once for the zone. The length
/// guard lives in [`internal_force_element`](SubModelKind::internal_force_element),
/// above the Gauss loop.
fn internal_force_into(
    model: BeamModel,
    geom: &CellGeom,
    stress: &SubElementField,
    forces: &[u32],
    shear: &[u32],
    fe: &mut [f64],
) {
    let n_dof = 2 * model.dofs_per_node();
    let (xa, xb) = (geom.node_coord(0), geom.node_coord(1));
    // The buffer lives outside the Gauss-point loop, as everywhere else:
    // `b_into` rewrites the whole block it occupies.
    let mut b: BeamB = [[0.0; 12]; 6];
    for g in 0..geom.n_gauss {
        let row = stress.row(geom.cell, g);
        // Absent, `Φ` is zero — and that absence *is* the statement that there
        // is no shear flexibility, not a fallback.
        let mut phi = [0.0_f64; 2];
        for (plane, &slot) in shear.iter().enumerate() {
            phi[plane] = row[slot as usize];
        }
        // The `SEG2` reference runs over [−1, 1], the beam's own functions
        // over [0, 1].
        let xi = 0.5 * (geom.gauss_xi(g)[0] + 1.0);
        b_into(model, xa, xb, phi, xi, &mut b);
        let w = geom.det_j_w(g);
        for (k, &slot) in forces.iter().enumerate() {
            let s = row[slot as usize] * w;
            for i in 0..n_dof {
                fe[i] += b[k][i] * s;
            }
        }
    }
}

/// The length of a cell, from its two endpoints — the span `Φ` is built on,
/// and the one piece of geometry a beam's law needs beyond its material.
pub(crate) fn span(xa: &[f64], xb: &[f64]) -> f64 {
    xa.iter()
        .zip(xb)
        .map(|(a, b)| (b - a) * (b - a))
        .sum::<f64>()
        .sqrt()
}

/// The span of one cell, guarded: every kernel that divides by the length
/// goes through here, so a cell of zero length gets the same error
/// everywhere instead of a `NaN`. Works in the three dimensions — `span` is
/// the distance, whatever the coordinates carry.
pub(crate) fn guarded_span(xa: &[f64], xb: &[f64], cell: usize, label: &str) -> Result<f64> {
    let l = span(xa, xb);
    if l <= f64::EPSILON {
        return Err(PyrucastError::Message(format!(
            "{label}: cell {cell} has zero length"
        )));
    }
    Ok(l)
}

// ─── The 3-D triad ──────────────────────────────────────────────────────────

fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn norm(a: [f64; 3]) -> f64 {
    (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt()
}

fn normalize(a: [f64; 3]) -> [f64; 3] {
    let n = norm(a);
    [a[0] / n, a[1] / n, a[2] / n]
}

/// Local axes `R = [x'; y'; z']` (rows, in global coordinates) of a member
/// pointing along `d`: `x'` along the beam, `y'`/`z'` from an automatic
/// global-Z reference (global Y for a member within a thousandth of vertical).
///
/// The [`frame3d`](crate::models::frame3d) kernels share this copy, so
/// strains, forces and stiffness share one orientation — which is what makes
/// `∫ Bᵀσ` and `K·u` comparable at all.
pub(crate) fn local_axes(d: [f64; 3]) -> [[f64; 3]; 3] {
    let x = normalize(d);
    let z_ref = if x[2].abs() > 0.999 {
        [0.0, 1.0, 0.0]
    } else {
        [0.0, 0.0, 1.0]
    };
    let y = normalize(cross(z_ref, x));
    let z = cross(x, y);
    [x, y, z]
}

// ─── The physics ────────────────────────────────────────────────────────────

/// The theory's name, which is the sub-model's label: Timoshenko with shear,
/// Bernoulli without.
fn theory(shear: bool) -> &'static str {
    if shear {
        "Timoshenko"
    } else {
        "Bernoulli"
    }
}

/// The shear ratios the state carries beside the section forces — one per
/// bending plane, `Φ = 12EI/(G·A_s·L²)`.
fn shear_ratios_of(model: BeamModel) -> &'static [&'static str] {
    match model {
        BeamModel::Frame3d => &["phi_y", "phi_z"],
        _ => &["phi"],
    }
}

/// A beam on `SEG2` cells: the exact element of Timoshenko, which is
/// Bernoulli's when the section does not deform in shear (`Φ = 0`).
///
/// ```
/// # use pyrucast::aggregate::Aggregate;
/// # use pyrucast::atoms::{ElementType, Interpolation, Node};
/// # use pyrucast::containers::finite_element_space::FiniteElementSpace;
/// # use pyrucast::containers::mesh::{Mesh, SubMesh};
/// # use pyrucast::coords::Coords;
/// # use pyrucast::handle::Handle;
/// # use pyrucast::models::beam::Beam;
/// # use pyrucast::models::SubModelKind;
/// # let coords = Handle::new(Coords::new(1).unwrap());
/// # let n: Vec<Node> = [[0.0], [2.0]]
/// #     .iter().map(|p| Node::create_in(coords.clone(), p).unwrap()).collect();
/// # let mut sm = SubMesh::new(coords.clone(), ElementType::SEG2);
/// # sm.add_cell(&[n[0].id(), n[1].id()])?;
/// # let mesh = Mesh::from_submesh(sm);
/// let hermite = FiniteElementSpace::new(&mesh, Interpolation::Hermite3)?;
/// let embedded = FiniteElementSpace::new(&mesh, Interpolation::ModelEmbedded)?;
/// // Without shear: Bernoulli, on the Hermite basis, with neither `G` nor `A_s`.
/// let bernoulli = Beam::new(hermite.get(0)?, false)?;
/// assert_eq!(bernoulli.material_components(), ["E", "I"]);
/// // With shear: the exact beam, whose interpolation depends on the material
/// // through Φ, so it belongs to the formulation, not to the space.
/// let timoshenko = Beam::new(embedded.get(0)?, true)?;
/// assert_eq!(timoshenko.material_components(), ["E", "I", "G", "A_s"]);
/// # Ok::<(), pyrucast::PyrucastError>(())
/// ```
#[derive(Clone, Serialize, Deserialize)]
pub struct Beam {
    pub(crate) fespace: Handle<SubFiniteElementSpace>,
    pub(crate) model: BeamModel,
    /// Whether the section deforms in shear (Timoshenko) or not (Bernoulli,
    /// `Φ = 0`).
    pub(crate) shear: bool,
}

impl Beam {
    /// A beam on `fespace`, with or without `shear`. The configuration follows
    /// the dimension of the mesh. Refuses a cell other than `SEG2`, an
    /// axisymmetric space, and an interpolation that does not match `shear`:
    /// `HERMITE3` without shear, `MODEL_EMBEDDED` with it.
    ///
    /// ```
    /// # use pyrucast::aggregate::Aggregate;
    /// # use pyrucast::atoms::{ElementType, Interpolation, Node};
    /// # use pyrucast::containers::finite_element_space::FiniteElementSpace;
    /// # use pyrucast::containers::mesh::{Mesh, SubMesh};
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # use pyrucast::models::beam::Beam;
    /// # let coords = Handle::new(Coords::new(1).unwrap());
    /// # let n: Vec<Node> = [[0.0], [2.0]]
    /// #     .iter().map(|p| Node::create_in(coords.clone(), p).unwrap()).collect();
    /// # let mut sm = SubMesh::new(coords.clone(), ElementType::SEG2);
    /// # sm.add_cell(&[n[0].id(), n[1].id()])?;
    /// # let mesh = Mesh::from_submesh(sm);
    /// let hermite = FiniteElementSpace::new(&mesh, Interpolation::Hermite3)?;
    /// let embedded = FiniteElementSpace::new(&mesh, Interpolation::ModelEmbedded)?;
    /// // Without shear, the beam interpolates with the Hermite cubics.
    /// assert!(Beam::new(embedded.get(0)?, false).is_err());
    /// // With shear, the basis depends on the material through Φ: no space
    /// // tabulates it, not even the Hermite one.
    /// assert!(Beam::new(hermite.get(0)?, true).is_err());
    /// # Ok::<(), pyrucast::PyrucastError>(())
    /// ```
    pub fn new(fespace: Handle<SubFiniteElementSpace>, shear: bool) -> Result<Self> {
        let label = theory(shear);
        let (space_dim, element_type, axisymmetric, interpolation) = {
            let s = fespace.read();
            (
                s.space_dim(),
                s.element_type(),
                s.is_axisymmetric(),
                s.interpolation(),
            )
        };
        if element_type != ElementType::SEG2 {
            return Err(PyrucastError::Message(format!(
                "{label}: a beam needs SEG2 elements, got {element_type}"
            )));
        }
        if shear && !interpolation.is_model_embedded() {
            return Err(PyrucastError::Message(format!(
                "Timoshenko: this element is the exact beam, whose interpolation is \
                 cubic/quadratic and depends on the material through Φ = 12EI/(G·A_s·L²) — it is \
                 owned by the formulation, not by the space. Build the subspace with \
                 `Interpolation::ModelEmbedded`; got {interpolation}."
            )));
        }
        if !shear && !interpolation.is_hermite() {
            return Err(PyrucastError::Message(format!(
                "Bernoulli: the beam interpolates its deflection with cubic Hermite functions, so \
                 it needs a HERMITE3 subspace — got {interpolation}. Build it with \
                 `FiniteElementSpace::new(&mesh, Interpolation::Hermite3)`. A Lagrange subspace \
                 would carry a linear deflection, whose curvature is identically zero."
            )));
        }
        if axisymmetric {
            return Err(PyrucastError::Message(format!(
                "{label}: a segment in a meridian plane is a shell of revolution, not a beam"
            )));
        }
        let model = BeamModel::from_space_dim(space_dim)
            .map_err(|e| PyrucastError::Message(format!("{label}: {e}")))?;
        Ok(Self {
            fespace,
            model,
            shear,
        })
    }

    /// How many of the configuration's section forces and strains the theory
    /// keeps: all of them with shear; without, it stops before the shear of
    /// each bending plane.
    fn section_count(&self) -> usize {
        let all = self.model.strains().len();
        if self.shear {
            all
        } else {
            all - shear_ratios_of(self.model).len()
        }
    }

    /// The material the shape functions depend on, through `Φ`: `E` and `G`,
    /// then the inertia and the shear area of each bending plane, in the order
    /// [`b_into`] takes them. Empty without shear.
    pub(crate) fn interpolation_components(&self) -> &'static [&'static str] {
        match (self.shear, self.model) {
            (false, _) => &[],
            (true, BeamModel::Frame3d) => &["E", "G", "I_z", "A_sy", "I_y", "A_sz"],
            (true, _) => &["E", "G", "I", "A_s"],
        }
    }

    /// `Φ` of each bending plane on a span `l`, zero without shear. `m` reads
    /// the material by position in
    /// [`interpolation_components`](Self::interpolation_components).
    pub(crate) fn interpolation_ratios(
        &self,
        m: impl Fn(usize) -> f64,
        l: f64,
    ) -> Result<[f64; 2]> {
        let mut ratios = [0.0_f64; 2];
        let names = self.interpolation_components();
        for (plane, k) in (2..names.len()).step_by(2).enumerate() {
            let gas = shear_gas(m(1), m(k + 1), names[k + 1], self.label())?;
            ratios[plane] = phi(m(0) * m(k), Some(gas), l);
        }
        Ok(ratios)
    }
}

impl SubModelKind for Beam {
    fn label(&self) -> &'static str {
        theory(self.shear)
    }

    fn fespace(&self) -> Option<&Handle<SubFiniteElementSpace>> {
        Some(&self.fespace)
    }

    fn primal_vars(&self) -> Vec<String> {
        owned_components(self.model.primal())
    }

    fn dual_vars(&self) -> Vec<String> {
        owned_components(self.model.dual())
    }

    fn physics(&self) -> &'static [Physics] {
        &[Physics::Mechanical]
    }

    fn as_behavior(&self) -> Option<&dyn BehaviorRules> {
        Some(self)
    }

    /// The beam model: 1-D, plane or space frame.
    fn detail(&self) -> String {
        self.model.to_string()
    }

    /// The shear stiffness `G·A_s` is what the shear adds. Without shear, no
    /// `A_s` — asking for a constant the theory does not use is a way of
    /// inviting the wrong one; `G` stays in 3-D, for the torsion.
    fn material_components(&self) -> Vec<String> {
        owned_components(match (self.model, self.shear) {
            (BeamModel::Planar1d, false) => &["E", "I"],
            (BeamModel::Frame2d, false) => &["E", "A", "I"],
            (BeamModel::Frame3d, false) => &["E", "A", "I_y", "I_z", "J", "G"],
            (BeamModel::Planar1d, true) => &["E", "I", "G", "A_s"],
            (BeamModel::Frame2d, true) => &["E", "A", "I", "G", "A_s"],
            (BeamModel::Frame3d, true) => &["E", "A", "I_y", "I_z", "J", "G", "A_sy", "A_sz"],
        })
    }

    /// `rho` for the mass, and — in the 1-D configuration — the full area `A`,
    /// which only the mass needs (the stiffness uses the shear area, or none).
    fn optional_material_components(&self) -> &'static [&'static str] {
        match self.model {
            BeamModel::Planar1d => &["A", "rho"],
            _ => &["rho"],
        }
    }

    /// The beam's geometric stiffness reads its axial force.
    fn element_state_reads(&self, kind: MatrixKind) -> Vec<String> {
        match kind {
            MatrixKind::Geometric => vec!["N".to_string()],
            _ => Vec::new(),
        }
    }

    fn matrices(&self) -> &'static [MatrixKind] {
        match self.model {
            // The geometric stiffness needs an axial force to be stiffened by,
            // which a pure-bending configuration does not have.
            BeamModel::Planar1d => &[MatrixKind::Stiffness, MatrixKind::Mass],
            _ => &[
                MatrixKind::Stiffness,
                MatrixKind::Mass,
                MatrixKind::Geometric,
            ],
        }
    }

    /// A linear section law: the consistent tangent **is** the elastic stiffness.
    fn tangent_is_stiffness(&self) -> bool {
        true
    }

    /// The plane and space frames delegate to [`crate::models::frame`] and
    /// [`crate::models::frame3d`], which hold the rotations to the global axes;
    /// a 1-D beam has none to make, so its blocks are the bare ones. The shear
    /// stiffness `G·A_s` goes to the kernels as an `Option`: `None` is `Φ = 0`.
    fn element_stiffness(
        &self,
        cells: &[KernelCell],
        material: &SubElementField,
        lay: &ElementLayout,
        ke: &mut [f64],
    ) -> Result<()> {
        let geom = &cells[0].geom;
        // Each configuration's contract (`material_components`), read through
        // the indices the zone resolved, in that order.
        let row = material.row(geom.cell, 0);
        let m = |k: usize| row[lay.material[k] as usize];
        let gas = |g: usize, a_s: usize, name: &str| -> Result<Option<f64>> {
            if self.shear {
                Ok(Some(shear_gas(m(g), m(a_s), name, self.label())?))
            } else {
                Ok(None)
            }
        };
        match self.model {
            // [E, I] (+ G, A_s), on `[w_A, θ_A, w_B, θ_B]`.
            BeamModel::Planar1d => {
                let l = guarded_span(
                    geom.node_coord(0),
                    geom.node_coord(1),
                    geom.cell,
                    self.label(),
                )?;
                let block = bending_4x4(m(0) * m(1), gas(2, 3, "A_s")?, l);
                for (out, v) in ke.iter_mut().zip(block.as_flattened()) {
                    *out += v;
                }
                Ok(())
            }
            // [E, A, I] (+ G, A_s)
            BeamModel::Frame2d => {
                frame::element_stiffness(geom, m(0) * m(1), m(0) * m(2), gas(3, 4, "A_s")?, ke)
            }
            // [E, A, I_y, I_z, J, G] (+ A_sy, A_sz)
            BeamModel::Frame3d => {
                let gas = if self.shear {
                    Some((
                        shear_gas(m(5), m(6), "A_sy", self.label())?,
                        shear_gas(m(5), m(7), "A_sz", self.label())?,
                    ))
                } else {
                    None
                };
                frame3d::element_stiffness(
                    geom,
                    m(0) * m(1),
                    m(5) * m(4),
                    m(0),
                    m(2),
                    m(3),
                    gas,
                    ke,
                )?;
                Ok(())
            }
        }
    }

    fn element_mass(
        &self,
        cells: &[KernelCell],
        material: &SubElementField,
        lay: &ElementLayout,
        ke: &mut [f64],
    ) -> Result<()> {
        let geom = &cells[0].geom;
        let row = material.row(geom.cell, 0);
        let m = |k: usize| row[lay.material[k] as usize];
        let gas = |g: usize, a_s: usize, name: &str| -> Result<Option<f64>> {
            if self.shear {
                Ok(Some(shear_gas(m(g), m(a_s), name, self.label())?))
            } else {
                Ok(None)
            }
        };
        // `rho` closes each configuration's list of optional components;
        // without it there is no mass to integrate.
        let rho = optional(
            row,
            lay,
            lay.optional_material.len() - 1,
            "rho",
            self.label(),
        )?;
        match self.model {
            // [E, I] (+ G, A_s) + optional [A, rho], translations and rotary
            // inertia on `[w_A, θ_A, w_B, θ_B]`.
            BeamModel::Planar1d => {
                let a = optional(row, lay, 0, "A", self.label())?;
                let l = guarded_span(
                    geom.node_coord(0),
                    geom.node_coord(1),
                    geom.cell,
                    self.label(),
                )?;
                let block = mass_4x4(rho * a, rho * m(1), m(0) * m(1), gas(2, 3, "A_s")?, l);
                for (out, v) in ke.iter_mut().zip(block.as_flattened()) {
                    *out += v;
                }
                Ok(())
            }
            // [E, A, I] (+ G, A_s)
            BeamModel::Frame2d => frame::element_mass(
                geom,
                rho * m(1),
                rho * m(2),
                m(0) * m(2),
                gas(3, 4, "A_s")?,
                ke,
            ),
            // [E, A, I_y, I_z, J, G] (+ A_sy, A_sz)
            BeamModel::Frame3d => {
                let gas = if self.shear {
                    Some((
                        shear_gas(m(5), m(6), "A_sy", self.label())?,
                        shear_gas(m(5), m(7), "A_sz", self.label())?,
                    ))
                } else {
                    None
                };
                frame3d::element_mass(geom, rho, m(1), m(2), m(3), m(0), gas, ke)?;
                Ok(())
            }
        }
    }

    /// The geometric stiffness reads the axial force.
    fn element_geometric(
        &self,
        cells: &[KernelCell],
        stress: &SubElementField,
        lay: &ElementLayout,
        ke: &mut [f64],
    ) -> Result<()> {
        let n = stress.row(cells[0].geom.cell, 0)[lay.state[0] as usize];
        match self.model {
            BeamModel::Planar1d => Err(PyrucastError::Message(format!(
                "{}: a pure-bending beam carries no axial force, so it has no \
                 geometric stiffness — use a 2-D or 3-D configuration",
                self.label()
            ))),
            BeamModel::Frame2d => frame::element_geometric(&cells[0].geom, n, ke),
            BeamModel::Frame3d => {
                frame3d::element_geometric(&cells[0].geom, n, ke)?;
                Ok(())
            }
        }
    }

    /// Internal forces `f = ∫ Bᵀ σ dx` — the **transpose** of the very `B` the
    /// beam's deformation operator applies ([`b_into`]), integrated against
    /// the section forces.
    ///
    /// The read list is the behaviour's own output, in its own order: the
    /// section forces first, conjugate to the leading rows of `B`, then the
    /// shear ratios its interpolation is built on. Without shear it stops where
    /// the section forces do: `Φ = 0`, so the shear rows of `B` vanish, and the
    /// beam reports no shear force to weigh them with.
    fn internal_force_reads(&self) -> Vec<String> {
        BehaviorSubModel::behavior_output_components(self)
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
        let forces = self.section_count();
        // The guard sits here, once per cell and before the Gauss loop:
        // `b_into` divides by the span, and a zero-length cell would write
        // `NaN` into every force rather than error.
        let geom = &cells[0].geom;
        guarded_span(
            geom.node_coord(0),
            geom.node_coord(1),
            geom.cell,
            self.label(),
        )?;
        internal_force_into(self.model, geom, stress, &lay[..forces], &lay[forces..], fe);
        Ok(())
    }
}

impl BehaviorSubModel for Beam {
    fn strain_operator(&self) -> StrainOperator {
        StrainOperator::Beam
    }

    /// The section strains of the configuration, without the shear strains
    /// when the theory has none.
    fn deformation_reads(&self) -> Vec<String> {
        owned_components(&self.model.strains()[..self.section_count()])
    }

    /// The section forces — **and**, with shear, the shear ratio `Φ` of each
    /// bending plane.
    ///
    /// `Φ` is not a section force, and nothing else in this crate keeps in the
    /// state a quantity its consumer could recompute. It is the one exception,
    /// and a deliberate one. The exact element's *interpolation* depends on the
    /// material through `Φ`, so its `B` — and with it `∫ Bᵀσ` — cannot be
    /// written without it; but the internal-force kernel is handed the state and
    /// not the material, that seam having never needed one (a continuum's `B` is
    /// the symmetric gradient, and knows nothing of any modulus). Carrying `Φ`
    /// in the state is what lets a beam's residual exist without giving every
    /// physics in the crate a material argument it would ignore.
    ///
    /// It earns its place in the field rather than being recomputed because the
    /// residual re-reads it at **every** Newton iteration.
    fn behavior_output_components(&self) -> Vec<String> {
        // Paired by position with `BeamModel::strains`: the shear force of
        // each bending plane closes the list.
        let forces: &[&str] = match self.model {
            BeamModel::Planar1d => &["M", "V"],
            BeamModel::Frame2d => &["N", "M", "V"],
            BeamModel::Frame3d => &["N", "M_y", "M_z", "T", "V_y", "V_z"],
        };
        let mut names = owned_components(&forces[..self.section_count()]);
        if self.shear {
            names.extend(owned_components(shear_ratios_of(self.model)));
        }
        names
    }

    /// The section forces from the generalised strains — a **linear** law, as
    /// for every structural element. The shear forces and `Φ` are written only
    /// with shear: a branch of the physics, the same for a whole zone.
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
        let m = |k: usize| material[lay.material[k] as usize];
        let e = |k: usize| end[lay.deformation[k] as usize];
        match self.model {
            // [E, I] (+ G, A_s) × [κ] (+ γ). No test on the material: the
            // deformation operator, which produces this input, has already
            // refused a non-positive `G·A_s`, and a Gauss point repeats the
            // question at every point of every cell.
            BeamModel::Planar1d => {
                out[0] = m(0) * m(1) * e(0); // E·I·κ
                if self.shear {
                    // The span: the only geometry `Φ` needs, and it is right there.
                    let l = span(geom.node_coord(0), geom.node_coord(1));
                    out[1] = m(2) * m(3) * e(1); // G·A_s·γ
                    out[2] = phi(m(0) * m(1), Some(m(2) * m(3)), l);
                }
            }
            // [E, A, I] (+ G, A_s) × [ε, κ] (+ γ)
            BeamModel::Frame2d => {
                out[0] = m(0) * m(1) * e(0); // E·A·ε
                out[1] = m(0) * m(2) * e(1); // E·I·κ
                if self.shear {
                    let l = span(geom.node_coord(0), geom.node_coord(1));
                    out[2] = m(3) * m(4) * e(2); // G·A_s·γ
                    out[3] = phi(m(0) * m(2), Some(m(3) * m(4)), l);
                }
            }
            // [E, A, I_y, I_z, J, G] (+ A_sy, A_sz) × [ε, κ_y, κ_z, torsion] (+ γ_y, γ_z)
            BeamModel::Frame3d => {
                out[0] = m(0) * m(1) * e(0); // E·A·ε
                out[1] = m(0) * m(2) * e(1); // E·I_y·κ_y
                out[2] = m(0) * m(3) * e(2); // E·I_z·κ_z
                out[3] = m(5) * m(4) * e(3); // G·J·torsion
                if self.shear {
                    let l = span(geom.node_coord(0), geom.node_coord(1));
                    out[4] = m(5) * m(6) * e(4); // G·A_sy·γ_y
                    out[5] = m(5) * m(7) * e(5); // G·A_sz·γ_z

                    // One `Φ` per bending plane, with its inertia and its
                    // reduced section, as `b_into` expects: x'-y' carries `I_z`
                    // and `A_sy`, x'-z' the other two.
                    out[6] = phi(m(0) * m(3), Some(m(5) * m(6)), l);
                    out[7] = phi(m(0) * m(2), Some(m(5) * m(7)), l);
                }
            }
        }
        Ok(())
    }
}

/// An optional component, read through the index the zone resolved — when
/// missing, it names itself in the error rather than silently being zero.
fn optional(row: &[f64], lay: &ElementLayout, slot: usize, name: &str, label: &str) -> Result<f64> {
    match lay.optional_material[slot] {
        ABSENT_COMPONENT => Err(PyrucastError::Message(format!(
            "{label} mass matrix: material component `{name}` is required"
        ))),
        i => Ok(row[i as usize]),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::aggregate::Aggregate;
    use crate::atoms::{Interpolation, Node, NodeId};
    use crate::containers::field::SubField;
    use crate::containers::finite_element_space::FiniteElementSpace;
    use crate::containers::mesh::{Mesh, SubMesh};
    use crate::coords::Coords;

    /// `Φ = 0` is Euler-Bernoulli, term for term. The two theories then share
    /// one derivation, and the shear-free limit is not a separate claim to
    /// maintain.
    #[test]
    fn no_shear_compliance_recovers_euler_bernoulli() {
        let (ei, l) = (2.5, 1.7);
        let k = bending_4x4(ei, None, l);
        let c = ei / (l * l * l);
        let want = [
            [12.0 * c, 6.0 * l * c, -12.0 * c, 6.0 * l * c],
            [6.0 * l * c, 4.0 * l * l * c, -6.0 * l * c, 2.0 * l * l * c],
            [-12.0 * c, -6.0 * l * c, 12.0 * c, -6.0 * l * c],
            [6.0 * l * c, 2.0 * l * l * c, -6.0 * l * c, 4.0 * l * l * c],
        ];
        for i in 0..4 {
            for j in 0..4 {
                assert!(
                    (k[i][j] - want[i][j]).abs() < 1e-12,
                    "[{i}][{j}]: {} vs {}",
                    k[i][j],
                    want[i][j]
                );
            }
        }
    }

    /// A huge shear stiffness converges to the same limit — the continuity that
    /// makes "Bernoulli is the shear-free Timoshenko" true in arithmetic and
    /// not only in words.
    #[test]
    fn a_stiff_shear_converges_to_the_shear_free_matrix() {
        let (ei, l) = (2.5, 1.7);
        let free = bending_4x4(ei, None, l);
        let stiff = bending_4x4(ei, Some(1e12), l);
        for i in 0..4 {
            for j in 0..4 {
                assert!((stiff[i][j] - free[i][j]).abs() < 1e-6 * free[0][0].abs());
            }
        }
    }

    /// Shear compliance **softens** the element: every diagonal bending term
    /// drops. A sign slip in `Φ` would stiffen it instead, and no closed-form
    /// comparison at a single `Φ` would notice.
    #[test]
    fn shear_compliance_softens_the_element() {
        let (ei, l) = (2.5, 1.7);
        let free = bending_4x4(ei, None, l);
        let soft = bending_4x4(ei, Some(0.5), l);
        assert!(soft[0][0] < free[0][0], "the deflection term should soften");
        assert!(soft[1][1] < free[1][1], "the rotation term should soften");
    }

    /// The two rigid-body modes cost no energy: a translation `[1,0,1,0]` and a
    /// rotation `[−L/2, 1, L/2, 1]`.
    #[test]
    fn rigid_body_modes_are_free() {
        let (ei, l, gas) = (2.5, 1.7, 3.0);
        let k = bending_4x4(ei, Some(gas), l);
        for mode in [[1.0, 0.0, 1.0, 0.0], [-l / 2.0, 1.0, l / 2.0, 1.0]] {
            for row in k.iter() {
                let f: f64 = (0..4).map(|j| row[j] * mode[j]).sum();
                assert!(f.abs() < 1e-9 * k[0][0].abs(), "rigid mode carries {f}");
            }
        }
    }
    /// At `Φ = 0` the shape functions are the Hermite cubics, and the rotation
    /// interpolation is their own derivative — `θ = w'`, which *is*
    /// Euler-Bernoulli. The two theories stay one derivation apart.
    #[test]
    fn without_shear_the_rotation_is_the_slope() {
        let l = 1.7;
        for k in 0..=10 {
            let xi = k as f64 / 10.0;
            let (_, n_t) = shape_functions(0.0, l, xi);
            // d(N_w)/dx by a central difference, against N_θ.
            let h = 1e-6;
            let (plus, _) = shape_functions(0.0, l, xi + h);
            let (minus, _) = shape_functions(0.0, l, xi - h);
            for i in 0..4 {
                let dn_dx = (plus[i] - minus[i]) / (2.0 * h * l);
                assert!(
                    (dn_dx - n_t[i]).abs() < 1e-6,
                    "N{}'({xi}) = {dn_dx} vs Nθ = {}",
                    i + 1,
                    n_t[i]
                );
            }
        }
    }

    /// The shear-free consistent mass is the classical Euler-Bernoulli table,
    /// `ρAL/420 · [156, 22L, 54, −13L; …]` — twelve numbers nobody disputes,
    /// and an oracle this integration owes nothing to.
    #[test]
    fn without_shear_the_mass_is_the_classical_table() {
        let (rho_a, l) = (2.5, 1.7);
        let m = mass_4x4(rho_a, 0.0, 1.0, None, l);
        let c = rho_a * l / 420.0;
        let (l2, ll) = (l * l, l);
        let want = [
            [156.0 * c, 22.0 * ll * c, 54.0 * c, -13.0 * ll * c],
            [22.0 * ll * c, 4.0 * l2 * c, 13.0 * ll * c, -3.0 * l2 * c],
            [54.0 * c, 13.0 * ll * c, 156.0 * c, -22.0 * ll * c],
            [-13.0 * ll * c, -3.0 * l2 * c, -22.0 * ll * c, 4.0 * l2 * c],
        ];
        for i in 0..4 {
            for j in 0..4 {
                assert!(
                    (m[i][j] - want[i][j]).abs() < 1e-10 * want[0][0],
                    "[{i}][{j}]: {} vs {}",
                    m[i][j],
                    want[i][j]
                );
            }
        }
    }

    /// Whatever `Φ`, a **rigid translation** carries exactly the mass of the
    /// member, `ρA·L`. This is the one property no interpolation may break, and
    /// it is what a mistyped coefficient would show up in.
    #[test]
    fn a_rigid_translation_carries_the_whole_mass() {
        let (rho_a, rho_i, ei, l) = (2.5, 0.4, 3.0, 1.7);
        for gas in [None, Some(1e-2), Some(1.0), Some(1e6)] {
            let m = mass_4x4(rho_a, rho_i, ei, gas, l);
            let unit = [1.0, 0.0, 1.0, 0.0]; // w = 1 everywhere
            let total: f64 = (0..4)
                .map(|a| (0..4).map(|b| unit[a] * m[a][b] * unit[b]).sum::<f64>())
                .sum();
            assert!(
                (total - rho_a * l).abs() < 1e-10 * rho_a * l,
                "gas={gas:?}: {total} vs {}",
                rho_a * l
            );
        }
    }

    /// The mass is symmetric and positive definite — checked through its
    /// diagonal and its quadratic form on a spread of vectors, since a mass that
    /// were not would let an eigenvalue solver return an imaginary frequency.
    #[test]
    fn the_mass_is_symmetric_and_positive() {
        let m = mass_4x4(2.5, 0.4, 3.0, Some(1.0), 1.7);
        for i in 0..4 {
            for j in 0..4 {
                assert!(
                    (m[i][j] - m[j][i]).abs() < 1e-12,
                    "asymmetric at [{i}][{j}]"
                );
            }
            assert!(m[i][i] > 0.0, "non-positive diagonal at {i}");
        }
        for v in [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [1.0, -1.0, 1.0, -1.0],
            [0.3, 0.7, -0.2, 0.9],
        ] {
            let q: f64 = (0..4)
                .map(|a| (0..4).map(|b| v[a] * m[a][b] * v[b]).sum::<f64>())
                .sum();
            assert!(q > 0.0, "non-positive quadratic form: {q}");
        }
    }

    /// Shear compliance **redistributes** mass without creating any: the total
    /// is invariant (above), while the rotation terms change. A mass that
    /// ignored `Φ` would be identical for every shear stiffness.
    #[test]
    fn shear_compliance_changes_the_rotational_terms() {
        let (rho_a, rho_i, ei, l) = (2.5, 0.4, 3.0, 1.7);
        let stiff = mass_4x4(rho_a, rho_i, ei, Some(1e6), l);
        let soft = mass_4x4(rho_a, rho_i, ei, Some(0.5), l);
        assert!(
            (stiff[1][1] - soft[1][1]).abs() > 1e-3 * stiff[1][1],
            "Φ leaves the rotational mass untouched: {} vs {}",
            stiff[1][1],
            soft[1][1]
        );
    }

    /// The shear strain is **constant** along the element and the curvature
    /// **linear** — `V' = 0` and `M' = V` on an unloaded span. Neither field
    /// is degenerate: the test says κ genuinely varies, and that γ is
    /// constant *and present*.
    #[test]
    fn the_shear_is_constant_and_the_curvature_linear() {
        let (l, ph) = (1.7, 0.8);
        let d = [0.0, 0.0, 0.5, 0.2]; // a clamped-free state
        let sample: Vec<(f64, f64)> = (0..=10)
            .map(|k| section_strains(ph, l, &d, k as f64 / 10.0))
            .collect();
        // γ constant.
        for (_, g) in &sample {
            assert!(
                (g - sample[0].1).abs() < 1e-12,
                "shear varies: {g} vs {}",
                sample[0].1
            );
        }
        // κ linear: its second difference vanishes.
        for w in sample.windows(3) {
            let d2 = w[0].0 - 2.0 * w[1].0 + w[2].0;
            assert!(d2.abs() < 1e-12, "curvature is not linear: {d2}");
        }
        // …and it genuinely varies, so "linear" is not "constant".
        assert!((sample[0].0 - sample[10].0).abs() > 1e-6);
        // …and the shear is genuinely there: a zero `γ` at every sample would
        // satisfy every assertion above while proving nothing about shear.
        assert!(
            sample[0].1.abs() > 1e-6,
            "γ = {} — the test would pass with no shear at all",
            sample[0].1
        );
    }

    /// Without shear compliance the curvature is the second derivative of the
    /// deflection, and the shear strain vanishes — Euler-Bernoulli, once more
    /// as the `Φ = 0` limit rather than as a separate derivation.
    #[test]
    fn without_shear_the_strain_is_bernoullis() {
        let l = 1.7;
        let d = [0.1, -0.2, 0.5, 0.3];
        for k in 0..=10 {
            let xi = k as f64 / 10.0;
            let (kappa, gamma) = section_strains(0.0, l, &d, xi);
            assert!(gamma.abs() < 1e-12, "shear-free γ = {gamma}");
            // κ against a central difference of the deflection interpolation.
            let h = 1e-4;
            let w_of = |xi: f64| -> f64 {
                let (n_w, _) = shape_functions(0.0, l, xi);
                (0..4).map(|i| n_w[i] * d[i]).sum()
            };
            let fd = (w_of(xi + h) - 2.0 * w_of(xi) + w_of(xi - h)) / (h * h * l * l);
            assert!((kappa - fd).abs() < 1e-4, "κ({xi}) = {kappa} vs w'' = {fd}");
        }
    }

    /// One `SEG2` from `a` to `b`, in whatever dimension the coordinates have.
    fn one_beam(a: &[f64], b: &[f64]) -> (Beam, NodeId, NodeId) {
        let coords = Handle::new(Coords::new(a.len() as u8).unwrap());
        let na = Node::create_in(coords.clone(), a).unwrap();
        let nb = Node::create_in(coords.clone(), b).unwrap();
        let mut mesh = Mesh::from_submesh(SubMesh::new(coords, ElementType::SEG2));
        mesh.add_cell(&[na.id(), nb.id()]).unwrap();
        let fes = FiniteElementSpace::new(&mesh, Interpolation::ModelEmbedded).unwrap();
        let beam = Beam::new(fes.get(0).unwrap(), true).unwrap();
        (beam, na.id(), nb.id())
    }

    fn material(beam: &Beam, pairs: &[(&str, f64)]) -> Handle<SubElementField> {
        let names: Vec<String> = pairs.iter().map(|(c, _)| (*c).to_string()).collect();
        let mut m = SubElementField::new(beam.fespace.clone(), names).unwrap();
        for (c, v) in pairs {
            m.set_uniform(c, *v).unwrap();
        }
        Handle::new(m)
    }

    /// The configuration is read from the mesh, and with it every DOF name.
    #[test]
    fn the_configuration_follows_the_dimension() {
        let (b1, _, _) = one_beam(&[0.0], &[2.0]);
        assert_eq!(b1.primal_vars(), ["w", "theta"]);
        let (b2, _, _) = one_beam(&[0.0, 0.0], &[2.0, 0.0]);
        assert_eq!(b2.primal_vars(), ["u_x", "u_y", "r_z"]);
        let (b3, _, _) = one_beam(&[0.0, 0.0, 0.0], &[2.0, 0.0, 0.0]);
        assert_eq!(b3.primal_vars().len(), 6);
    }

    /// A Lagrange subspace is refused, and the message says why rather than
    /// leaving the caller to guess which space a beam wants.
    #[test]
    fn a_lagrange_subspace_is_refused() {
        let coords = Handle::new(Coords::new(1).unwrap());
        let a = Node::create_in(coords.clone(), &[0.0]).unwrap();
        let b = Node::create_in(coords.clone(), &[1.0]).unwrap();
        let mut mesh = Mesh::from_submesh(SubMesh::new(coords, ElementType::SEG2));
        mesh.add_cell(&[a.id(), b.id()]).unwrap();
        let fes = FiniteElementSpace::lagrange1(&mesh).unwrap();
        let err = match Beam::new(fes.get(0).unwrap(), true) {
            Err(e) => e.to_string(),
            Ok(_) => panic!("a Lagrange subspace should be refused"),
        };
        assert!(err.contains("ModelEmbedded"), "message: {err}");
    }

    /// The exact element combines the bending and shear compliances **in
    /// series** — bend the member and shear it, and the two give way one after
    /// the other. That is the physical content of the `Φ` correction, and it
    /// holds in every configuration. What is asserted is the **direct**
    /// stiffness `K[w, w]`, not a tip stiffness: the tip of a cantilever
    /// condenses the rotations out, and this entry does not.
    #[test]
    fn the_direct_stiffness_is_the_two_compliances_in_series() {
        let l = 2.0;
        let (e, i, g, a_s) = (3.0, 2.0, 5.0, 2.0);
        let (ei, gas) = (e * i, g * a_s);
        let series = 1.0 / (l * l * l / (12.0 * ei) + l / gas);

        // 1-D: the bare block.
        let (beam, a, _) = one_beam(&[0.0], &[l]);
        let mat = material(&beam, &[("E", e), ("I", i), ("G", g), ("A_s", a_s)]);
        let k = &SubModel::Beam(beam).stiffness_blocks(&mat).unwrap()[0];
        assert!((k.get(a, "f_w", a, "w").unwrap() - series).abs() < 1e-9);

        // 2-D: the same block, rotated, and decoupled from the axial term.
        let (frame, a2, _) = one_beam(&[0.0, 0.0], &[l, 0.0]);
        let mat = material(
            &frame,
            &[("E", e), ("A", 4.0), ("I", i), ("G", g), ("A_s", a_s)],
        );
        let k = &SubModel::Beam(frame).stiffness_blocks(&mat).unwrap()[0];
        assert!((k.get(a2, "f_y", a2, "u_y").unwrap() - series).abs() < 1e-9);
        assert!((k.get(a2, "f_x", a2, "u_x").unwrap() - e * 4.0 / l).abs() < 1e-9);
        assert!(k.get(a2, "f_x", a2, "u_y").unwrap().abs() < 1e-9);
    }

    /// A vertical member puts the axial term on `u_y` — the local axes are read
    /// from the geometry, with no orientation data to supply.
    #[test]
    fn a_vertical_member_finds_its_own_axes() {
        let l = 2.0;
        let (e, area) = (3.0, 4.0);
        let (frame, a, _) = one_beam(&[0.0, 0.0], &[0.0, l]);
        let mat = material(
            &frame,
            &[("E", e), ("A", area), ("I", 2.0), ("G", 5.0), ("A_s", 2.0)],
        );
        let k = &SubModel::Beam(frame).stiffness_blocks(&mat).unwrap()[0];
        assert!((k.get(a, "f_y", a, "u_y").unwrap() - e * area / l).abs() < 1e-9);
        assert!(k.get(a, "f_y", a, "u_x").unwrap().abs() < 1e-9);
    }

    /// A pure-bending beam has no axial force, so it declares no geometric
    /// stiffness — rather than assembling an empty one that would read as "this
    /// member cannot buckle".
    #[test]
    fn a_pure_bending_beam_declares_no_geometric_stiffness() {
        let (b1, _, _) = one_beam(&[0.0], &[2.0]);
        assert!(!b1.matrices().contains(&MatrixKind::Geometric));
        let (b2, _, _) = one_beam(&[0.0, 0.0], &[2.0, 0.0]);
        assert!(b2.matrices().contains(&MatrixKind::Geometric));
    }
}

crate::physics_operator! {
    /// Timoshenko-beam `Model` spanning **every** subspace of `fespace`.
    /// Parent-level operator; material (`E`, `I`, `G`, `A_s`) is
    /// supplied at assembly time.
    ///
    /// ```
    /// # use pyrucast::aggregate::Aggregate;
    /// # use pyrucast::atoms::{ElementType, Node};
    /// # use pyrucast::containers::finite_element_space::FiniteElementSpace;
    /// # use pyrucast::containers::mesh::{Mesh, SubMesh};
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # use pyrucast::ops::model;
    /// # let coords = Handle::new(Coords::new(2).unwrap());
    /// # let n: Vec<Node> = [[0.0, 0.0], [1.0, 0.0]]
    /// #     .iter().map(|p| Node::create_in(coords.clone(), p).unwrap()).collect();
    /// # use pyrucast::atoms::Interpolation;
    /// # let mut b = SubMesh::new(coords.clone(), ElementType::SEG2);
    /// # b.add_cell(&[n[0].id(), n[1].id()])?;
    /// let beams =
    ///     FiniteElementSpace::new(&Mesh::from_submesh(b), Interpolation::ModelEmbedded)?;
    /// let m = model::timoshenko(&beams)?;
    /// assert_eq!(m.len(), 1);
    /// # Ok::<(), pyrucast::PyrucastError>(())
    /// ```
    pub fn timoshenko(fespace) via SubModel::timoshenko;
    python: "Timoshenko beam, which deforms in shear, on SEG2 cells.\n\nThe configuration follows the mesh:\n\n| `Coords` | unknowns per node | material | section forces |\n|---|---|---|---|\n| 1-D | `w`, `theta` | `E, I, G, A_s` | `M, V` |\n| 2-D | `u_x, u_y, r_z` | `+ A` | `N, M, V` |\n| 3-D | six | `E, A, I_y, I_z, J, G, A_sy, A_sz` | `N, M_y, M_z, T, V_y, V_z` |\n\nRead the unknowns back with `model.primal_vars()`. The element is the\n**exact** one — the closed form driven by `Φ = 12EI/(G·A_s·L²)` —, so one\nelement per member suffices. Prefer `pyrucast.model.bernoulli` for a slender\nmember, where the shear compliance is negligible.\n\n# Parameters\n\n- `fespace`: the FE space, on SEG2 cells. The shape functions depend on the\n  material through `Φ`, so no space can tabulate them: build it with\n  `FiniteElementSpace(mesh, interpolation=\"MODEL_EMBEDDED\")`.\n\n# Returns\n\nA `Model` with one sub-model per subspace of `fespace`.\n\n# Raises\n\n`RuntimeError` if a cell is not SEG2, or for a subspace that is not\n`MODEL_EMBEDDED`."
}

crate::physics_operator! {
    /// Euler-Bernoulli beam `Model` spanning **every** subspace of `fespace`.
    /// Parent-level operator; material is supplied at assembly time.
    ///
    /// ```
    /// # use pyrucast::aggregate::Aggregate;
    /// # use pyrucast::atoms::{ElementType, Node};
    /// # use pyrucast::containers::finite_element_space::FiniteElementSpace;
    /// # use pyrucast::containers::mesh::{Mesh, SubMesh};
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # use pyrucast::ops::model;
    /// # let coords = Handle::new(Coords::new(2).unwrap());
    /// # let n: Vec<Node> = [[0.0, 0.0], [1.0, 0.0]]
    /// #     .iter().map(|p| Node::create_in(coords.clone(), p).unwrap()).collect();
    /// # use pyrucast::atoms::Interpolation;
    /// # let mut b = SubMesh::new(coords.clone(), ElementType::SEG2);
    /// # b.add_cell(&[n[0].id(), n[1].id()])?;
    /// let beams = FiniteElementSpace::new(&Mesh::from_submesh(b), Interpolation::Hermite3)?;
    /// let m = model::bernoulli(&beams)?;
    /// assert_eq!(m.len(), 1);
    /// # Ok::<(), pyrucast::PyrucastError>(())
    /// ```
    pub fn bernoulli(fespace) via SubModel::bernoulli;
    python: "Euler-Bernoulli beam, without transverse shear, on SEG2 cells.\n\nPlane sections stay normal to the deflected axis. The configuration follows\nthe mesh: a 1-D `Coords` gives a pure-bending beam (unknowns `w`, `theta`;\nmaterial `E`, `I`), a 2-D one a plane frame (`u_x, u_y, r_z`; `+ A`), a 3-D\none a space frame (six unknowns; `+ I_y, I_z, J, G`). Read them back with\n`model.primal_vars()`.\n\nThe cubic Hermite basis makes the element **nodally exact** wherever the\ninterior carries no distributed load, so one element per member suffices for\na frame. Prefer `pyrucast.model.timoshenko` for a stocky member, where the\nshear compliance matters. The exact Timoshenko element converges to this one\nas the shear stiffness grows — no locking on the way — so Bernoulli is chosen\nfor what it does not ask: no shear constants to supply (in 3-D, `G` remains,\nfor the torsion), and a tabulable Hermite basis.\n\n# Parameters\n\n- `fespace`: the FE space, on SEG2 cells with the `HERMITE3` interpolation —\n  `FiniteElementSpace(mesh, interpolation=\"HERMITE3\")`. A Lagrange subspace\n  would carry a linear deflection, of zero curvature, and is refused.\n\n# Returns\n\nA `Model` with one sub-model per subspace of `fespace`.\n\n# Raises\n\n`RuntimeError` if a cell is not SEG2, or for a subspace that is not\n`HERMITE3`."
}
