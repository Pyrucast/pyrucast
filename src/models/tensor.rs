//! The **Voigt** representation of a symmetric tensor — the kinematic
//! hypothesis that fixes its layout, the names that go with it, and the algebra
//! on top.
//!
//! Nothing here belongs to one physics. [`Kinematics`] is used by elasticity,
//! plasticity and damage alike; the invariants by anything reading a stress.
//! The type used to be called `Kinematics` and to live in
//! `models/elasticity.rs` — a name and a place that said elasticity where it
//! meant *how a 3-D problem is reduced*.
//!
//! Voigt order is `[xx, yy, zz, yz, xz, xy]`, with **engineering** shear.

use nalgebra::Matrix3;
use serde::{Deserialize, Serialize};

/// Which 2-D assumption (or 3-D solid) to use for the constitutive matrix.
///
/// Every 2-D kinematics carries the same four Voigt components
/// `[xx, yy, zz, xy]`; what differs is what `zz` holds — zero stress in plane
/// stress, zero strain in plane strain, the hoop on a body of revolution.
///
/// ```
/// # use pyrucast::models::tensor::Kinematics;
/// # use pyrucast::models::continuum::elastic;
/// // Four Voigt components in 2-D, whatever the assumption; six in 3-D.
/// assert_eq!(elastic::constitutive(210e3, 0.3, Kinematics::PlaneStress, 2).len(), 4);
/// assert_eq!(elastic::constitutive(210e3, 0.3, Kinematics::Axisymmetric, 2).len(), 4);
/// assert_eq!(elastic::constitutive(210e3, 0.3, Kinematics::Full3D, 3).len(), 6);
/// ```
/// # use pyrucast::models::tensor::Kinematics;
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Kinematics {
    /// 2-D plane stress (thin plate loaded in its plane): `σzz = 0`, and the
    /// law solves the out-of-plane `εzz` it reads past.
    PlaneStress,
    /// 2-D plane strain (long prismatic body): the displacement gives
    /// `εzz = 0`, and `σzz` follows from the law.
    PlaneStrain,
    /// 2-D meridian plane of a body of revolution: four Voigt components, the
    /// hoop strain `ε_θθ = u_r / r` among them. Requires an axisymmetric
    /// geometry.
    Axisymmetric,
    /// The **unreduced** problem: full 3-D, no plane assumption.
    ///
    /// Named for what it is rather than for the object it describes —
    /// the other three name a hypothesis, this one names its absence.
    /// The name it answers to stays `"full_3d"`, the term the field uses
    /// (Cast3M, Abaqus) and the one the Cast3M correspondence documents.
    Full3D,
}

impl Kinematics {
    /// Whether this kinematics carries the hoop (θθ) component — i.e. is
    /// [`Axisymmetric`](Self::Axisymmetric).
    ///
    /// ```
    /// # use pyrucast::models::tensor::Kinematics;
    /// # use pyrucast::models::continuum::elastic;
    /// // Only the meridian plane of a body of revolution carries the hoop
    /// // strain ε_θθ = u_r / r.
    /// assert!(Kinematics::Axisymmetric.is_axisymmetric());
    /// assert!(!Kinematics::PlaneStrain.is_axisymmetric());
    /// ```
    pub fn is_axisymmetric(self) -> bool {
        self == Self::Axisymmetric
    }
}

impl crate::named::Named for Kinematics {
    const LABEL: &'static str = "kinematics";
    const VALUES: &'static [Self] = &[
        Self::PlaneStress,
        Self::PlaneStrain,
        Self::Axisymmetric,
        Self::Full3D,
    ];

    fn name(self) -> &'static str {
        match self {
            Self::PlaneStress => "plane_stress",
            Self::PlaneStrain => "plane_strain",
            Self::Axisymmetric => "axisymmetric",
            Self::Full3D => "full_3d",
        }
    }

    /// `solid` — the field's own word (Cast3M, Abaqus), and the one the
    /// Cast3M correspondence documents. Accepted on input, never printed back:
    /// the canonical name states the *hypothesis*, the alias names the object.
    fn aliases() -> &'static [(&'static str, Self)] {
        &[("solid", Self::Full3D)]
    }
}

/// Axis suffixes for the vector components, indexed by spatial direction.
const AXES: [&str; 3] = ["x", "y", "z"];

/// Where each 2-D Voigt slot `[xx, yy, zz, xy]` sits in the full 3-D order
/// `[xx, yy, zz, yz, xz, xy]` — for every 2-D kinematics alike. The whole 2-D
/// specialisation of a law is this one index map: its state and its return map
/// stay full 3-D, only the projection in and out changes; `yz` and `xz` vanish
/// by the plane (or axial) symmetry.
pub(crate) const VOIGT_2D: [usize; 4] = [0, 1, 2, 5];

/// The 3-D slots, in their own order: the identity map of a solid.
pub(crate) const VOIGT_3D: [usize; 6] = [0, 1, 2, 3, 4, 5];

/// Which slots of the full 3-D order the Voigt components of a `space_dim`
/// continuum fill, in their order: [`VOIGT_2D`] or [`VOIGT_3D`].
pub(crate) fn voigt_slots(space_dim: usize) -> &'static [usize] {
    if space_dim == 2 {
        &VOIGT_2D
    } else {
        &VOIGT_3D
    }
}

pub(crate) fn primal_name(a: usize) -> String {
    format!("u_{}", AXES[a])
}

pub(crate) fn dual_name(a: usize) -> String {
    format!("f_{}", AXES[a])
}

/// The symmetric matrix of a tensor stored `[xx, yy, zz, yz, xz, xy]`, its
/// shears **tensor** components (`ε_xy`, not `γ_xy = 2 ε_xy`).
pub(crate) fn symmetric_matrix(t: &[f64; 6]) -> Matrix3<f64> {
    let [xx, yy, zz, yz, xz, xy] = *t;
    Matrix3::new(xx, xy, xz, xy, yy, yz, xz, yz, zz)
}

/// The six components of a symmetric matrix: the inverse of
/// [`symmetric_matrix`].
pub(crate) fn symmetric_components(m: &Matrix3<f64>) -> [f64; 6] {
    [
        m[(0, 0)],
        m[(1, 1)],
        m[(2, 2)],
        m[(1, 2)],
        m[(0, 2)],
        m[(0, 1)],
    ]
}

/// Project the full 3-D stress to the Voigt slot `r` of a `space_dim`
/// continuum: 2-D order `[xx, yy, zz, xy]`, 3-D the full
/// `[xx, yy, zz, yz, xz, xy]`.
pub(crate) fn voigt_stress(sigma: &[f64; 6], space_dim: usize, r: usize) -> f64 {
    sigma[voigt_slots(space_dim)[r]]
}

/// How many stress components [`voigt_names`] lists — the same answer without
/// building the list: 4 in 2-D, 6 in 3-D.
///
/// A behaviour kernel needs the *count* at every Gauss point (to know where its
/// state variables start) and never the names; allocating a `Vec<String>` to
/// read its length would be one allocation per point.
pub(crate) fn stress_count(space_dim: usize) -> usize {
    voigt_slots(space_dim).len()
}

/// The Voigt components of a symmetric tensor of the continuum under `prefix`,
/// in the order the laws' indices assume: `[xx, yy, zz, xy]` in 2-D — the
/// out-of-plane `zz`, the hoop `θθ` on a body of revolution (`x = r`,
/// `y = z`) — and the six `[xx, yy, zz, yz, xz, xy]` in 3-D. The strain a law
/// reads and the stress it writes share this layout, each under its own name.
pub(crate) fn voigt_names(prefix: &str, space_dim: usize) -> Vec<String> {
    const SUFFIXES: [&str; 6] = ["xx", "yy", "zz", "yz", "xz", "xy"];
    voigt_slots(space_dim)
        .iter()
        .map(|&s| format!("{prefix}_{}", SUFFIXES[s]))
        .collect()
}

/// First invariant `I₁ = tr(σ)`.
///
/// ```
/// # use pyrucast::models::tensor;
/// # use pyrucast::models::plasticity::law;
/// // I₁ = tr(σ) : la part sphérique, trois fois la pression moyenne.
/// assert_eq!(tensor::i1(&[1.0, 2.0, 3.0, 9.0, 9.0, 9.0]), 6.0);
/// ```
/// # use pyrucast::models::tensor;
pub fn i1(sigma: &[f64; 6]) -> f64 {
    sigma[0] + sigma[1] + sigma[2]
}

/// The stress deviator `s = σ − (I₁/3)·I` (same Voigt order).
///
/// ```
/// # use pyrucast::models::tensor;
/// # use pyrucast::models::plasticity::law;
/// // The deviator is trace-free, and leaves the shears untouched.
/// let s = tensor::deviator(&[3.0, 0.0, 0.0, 0.0, 0.0, 5.0]);
/// assert!(tensor::i1(&s).abs() < 1e-12);
/// assert_eq!(s[5], 5.0);
/// ```
/// # use pyrucast::models::tensor;
pub fn deviator(sigma: &[f64; 6]) -> [f64; 6] {
    let mean = i1(sigma) / 3.0;
    [
        sigma[0] - mean,
        sigma[1] - mean,
        sigma[2] - mean,
        sigma[3],
        sigma[4],
        sigma[5],
    ]
}

/// Second deviatoric invariant `J₂ = ½ s:s` (off-diagonals counted twice).
///
/// ```
/// # use pyrucast::models::tensor;
/// # use pyrucast::models::plasticity::law;
/// // J₂ = ½ s:s, the off-diagonal terms counted **twice**.
/// assert_eq!(tensor::j2(&[0.0, 0.0, 0.0, 0.0, 0.0, 1.0]), 1.0);
/// // Pressure insensitive: adding a spherical part changes nothing.
/// let a = tensor::j2(&[1.0, -1.0, 0.0, 0.0, 0.0, 0.0]);
/// let b = tensor::j2(&[101.0, 99.0, 100.0, 0.0, 0.0, 0.0]);
/// assert!((a - b).abs() < 1e-9);
/// ```
/// # use pyrucast::models::tensor;
pub fn j2(sigma: &[f64; 6]) -> f64 {
    let s = deviator(sigma);
    0.5 * (s[0] * s[0]
        + s[1] * s[1]
        + s[2] * s[2]
        + 2.0 * (s[3] * s[3] + s[4] * s[4] + s[5] * s[5]))
}

/// Third deviatoric invariant `J₃ = det(s)`.
///
/// ```
/// # use pyrucast::models::tensor;
/// # use pyrucast::models::plasticity::law;
/// // J₃ = det(s) — what distinguishes tension from compression, and makes
/// // the Lode angle of the four-parameter criteria.
/// assert!(tensor::j3(&[1.0, 1.0, 1.0, 0.0, 0.0, 0.0]).abs() < 1e-12);
/// assert!(tensor::j3(&[2.0, -1.0, -1.0, 0.0, 0.0, 0.0]) > 0.0);
/// ```
/// # use pyrucast::models::tensor;
pub fn j3(sigma: &[f64; 6]) -> f64 {
    let s = deviator(sigma);
    // det of the symmetric tensor [[s0, s5, s4], [s5, s1, s3], [s4, s3, s2]].
    s[0] * (s[1] * s[2] - s[3] * s[3]) - s[5] * (s[5] * s[2] - s[3] * s[4])
        + s[4] * (s[5] * s[3] - s[1] * s[4])
}

/// von Mises equivalent stress `q = √(3 J₂)`.
///
/// ```
/// # use pyrucast::models::tensor;
/// # use pyrucast::models::plasticity::law;
/// // q = √(3 J₂). En traction uniaxiale, q vaut la contrainte appliquée.
/// let q = tensor::von_mises_stress(&[300.0, 0.0, 0.0, 0.0, 0.0, 0.0]);
/// assert!((q - 300.0).abs() < 1e-9);
/// ```
/// # use pyrucast::models::tensor;
pub fn von_mises_stress(sigma: &[f64; 6]) -> f64 {
    (3.0 * j2(sigma)).sqrt()
}

/// `½(D + Dᵀ)` — exact, and the identity on an already-symmetric matrix.
pub(crate) fn symmetrise(d: [[f64; 6]; 6]) -> [[f64; 6]; 6] {
    let mut out = [[0.0; 6]; 6];
    for i in 0..6 {
        for j in 0..6 {
            out[i][j] = 0.5 * (d[i][j] + d[j][i]);
        }
    }
    out
}
