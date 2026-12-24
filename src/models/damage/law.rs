//! Damage laws — identity, contract, and what they share.
//!
//! `<physique>/law.rs` : the enum an archive stores, the trait the physics
//! calls, and the data both need. The physics itself is one level up in
//! `damage.rs`; each law sits in its own file next door. Same shape as
//! `plasticity/law.rs`.

use crate::error::Result;
use crate::models::continuum::material::MatRead;
use crate::models::plasticity::law::MAX_INTERNAL_VARS;
use serde::{Deserialize, Serialize};
/// Which damage law a [`Continuum`](crate::models::continuum::Continuum) obeys,
/// as [`Law::Damage`](crate::models::continuum::Law::Damage).
///
/// The same attribute pattern as [`PlasticLaw`](crate::models::plasticity::law::PlasticLaw):
/// the DOFs, the elastic operator and the incremental montage are shared, and
/// only the law that turns a strain into a degraded stress differs.
///
/// ```
/// # use pyrucast::aggregate::Aggregate;
/// # use pyrucast::atoms::{ElementType, Node};
/// # use pyrucast::containers::element_field::SubElementField;
/// # use pyrucast::containers::finite_element_space::FiniteElementSpace;
/// # use pyrucast::containers::mesh::{Mesh, SubMesh};
/// # use pyrucast::coords::Coords;
/// # use pyrucast::handle::Handle;
/// # use pyrucast::models::damage::{self};
/// # use pyrucast::models::continuum::material::MatRead;
/// # use pyrucast::models::damage::law::{self, DamageLaw};
/// # use pyrucast::models::continuum::elastic;
/// # let coords = Handle::new(Coords::new(2).unwrap());
/// # let n: Vec<Node> = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]
/// #     .iter().map(|p| Node::create_in(coords.clone(), p).unwrap()).collect();
/// # let mut sm = SubMesh::new(coords.clone(), ElementType::TRI3);
/// # sm.add_cell(&[n[0].id(), n[1].id(), n[2].id()]).unwrap();
/// # let fes = FiniteElementSpace::lagrange1(&Mesh::from_submesh(sm)).unwrap();
/// # let material = SubElementField::from_uniform_per_component(
/// #     fes.get(0).unwrap(), vec!["E".into(), "nu".into(), "eps_d0".into(), "A_t".into(), "B_t".into(), "A_c".into(), "B_c".into()], &[30000.0, 0.2, 0.0001, 0.8, 20000.0, 1.4, 1850.0]).unwrap();
/// # let idx_mat: Vec<u32> = (0..material.point_values(0, 0).unwrap().len() as u32).collect();
/// # let opt_mat = [pyrucast::containers::field::ABSENT_COMPONENT; 8];
/// # let mat = MatRead::new(material.point_values(0, 0).unwrap(), &idx_mat, &[]);
/// // Same pattern as `PlasticLaw`: the DOFs, the elastic operator and the
/// // incremental setup are shared; only the degrading law differs
/// // la contrainte.
/// assert_eq!(DamageLaw::ALL.len(), 3);
/// assert_eq!(DamageLaw::Mazars.internal_names(), vec!["kappa".to_string()]);
/// # Ok::<(), pyrucast::PyrucastError>(())
/// ```
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum DamageLaw {
    /// Mazars — one scalar, two branches blended. Concrete.
    #[default]
    Mazars,
    /// Two damages, tension and compression apart — recovers the compressive
    /// stiffness when a crack closes.
    DamageTc,
    /// Orthotropic damage of a woven ceramic-matrix composite, one damage per
    /// weave direction.
    SicSic,
}

/// The **direct-update** family of constitutive laws: strain and previous state
/// in, new state out, with no elastic predictor in between.
///
/// The trait is named after that **integration structure**, not after a physical
/// family, because the structure is what fixes its signature. Damage laws live
/// here today; a viscoelastic law — state, `dt`, a tangent, but no return
/// mapping — would join them. Its siblings are
/// [`StatelessLawKind`](crate::models::elasticity::law::StatelessLawKind)
/// (`σ = f(ε)`, no state at all) and
/// [`ReturnMapLawKind`](crate::models::plasticity::law::ReturnMapLawKind)
/// (predictor plus projection).
///
/// Same division of labour as [`SubModelKind`] one level up: the enum
/// [`DamageLaw`] carries the **physical identity** — what an archive stores —
/// and the trait carries the **integration structure**, so a single `match`
/// (`DamageLaw::as_law`) relates the two.
///
/// Adding a law: a unit struct and its `impl` in the law's own file, plus one
/// arm in `as_law`.
pub(crate) trait DirectUpdateLawKind: Sync {
    /// The material components the law reads. `space_dim` matters for a law
    /// whose orthotropy has a different count in plane and in space.
    fn material_components(&self, space_dim: usize) -> &'static [&'static str];

    /// Advance the law by one strain increment, for one Gauss point.
    fn update(
        &self,
        eps: &[f64; 6],
        start: &[f64],
        mat: &MatRead,
        space_dim: usize,
    ) -> Result<DamageUpdate>;

    /// The law's internal variables, beyond the reported `damage`.
    fn internal_names(&self) -> Vec<String>;

    /// What [`update`](Self::update) reads of the previous state, in the order
    /// of `start`. A damage is irreversible: it is among them, and the update
    /// keeps the larger of the old and new values. The default holds for a law
    /// whose damages are internal variables; the one whose damage is the
    /// reported scalar adds `damage`.
    fn state_reads(&self) -> Vec<String> {
        self.internal_names()
    }
}

impl DamageLaw {
    /// The behaviour behind this identity — **the only `match` per law**.
    pub(crate) fn as_law(self) -> &'static dyn DirectUpdateLawKind {
        match self {
            Self::Mazars => &super::mazars::Mazars,
            Self::DamageTc => &super::damage_tc::DamageTc,
            Self::SicSic => &super::sic_sic::SicSic,
        }
    }

    /// The lowercase name (the inverse of
    /// [`from_name`](crate::named::Named::from_name)).
    ///
    /// ```
    /// # use pyrucast::aggregate::Aggregate;
    /// # use pyrucast::atoms::{ElementType, Node};
    /// # use pyrucast::containers::element_field::SubElementField;
    /// # use pyrucast::containers::finite_element_space::FiniteElementSpace;
    /// # use pyrucast::containers::mesh::{Mesh, SubMesh};
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # use pyrucast::models::damage::{self};
    /// # use pyrucast::models::continuum::material::MatRead;
    /// # use pyrucast::models::damage::law::{self, DamageLaw};
    /// # use pyrucast::models::continuum::elastic;
    /// # let coords = Handle::new(Coords::new(2).unwrap());
    /// # let n: Vec<Node> = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]
    /// #     .iter().map(|p| Node::create_in(coords.clone(), p).unwrap()).collect();
    /// # let mut sm = SubMesh::new(coords.clone(), ElementType::TRI3);
    /// # sm.add_cell(&[n[0].id(), n[1].id(), n[2].id()]).unwrap();
    /// # let fes = FiniteElementSpace::lagrange1(&Mesh::from_submesh(sm)).unwrap();
    /// # let materiau = SubElementField::from_uniform_per_component(
    /// #     fes.get(0).unwrap(), vec!["E".into(), "nu".into(), "eps_d0".into(), "A_t".into(), "B_t".into(), "A_c".into(), "B_c".into()], &[30000.0, 0.2, 0.0001, 0.8, 20000.0, 1.4, 1850.0]).unwrap();
    /// # let idx_mat: Vec<u32> = (0..materiau.point_values(0, 0).unwrap().len() as u32).collect();
    /// # let opt_mat = [pyrucast::containers::field::ABSENT_COMPONENT; 8];
    /// # let mat = MatRead::new(materiau.point_values(0, 0).unwrap(), &idx_mat, &[]);
    /// # use pyrucast::named::Named;
    /// // The exact inverse of `from_name`, for the three laws.
    /// assert!(DamageLaw::ALL.iter()
    ///     .all(|l| DamageLaw::from_name(l.name()) == Some(*l)));
    /// # Ok::<(), pyrucast::PyrucastError>(())
    /// ```
    pub fn name(self) -> &'static str {
        match self {
            Self::Mazars => "mazars",
            Self::DamageTc => "damage_tc",
            Self::SicSic => "sic_sic",
        }
    }

    /// Every law, in declaration order.
    ///
    /// ```
    /// # use pyrucast::aggregate::Aggregate;
    /// # use pyrucast::atoms::{ElementType, Node};
    /// # use pyrucast::containers::element_field::SubElementField;
    /// # use pyrucast::containers::finite_element_space::FiniteElementSpace;
    /// # use pyrucast::containers::mesh::{Mesh, SubMesh};
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # use pyrucast::models::damage::{self};
    /// # use pyrucast::models::continuum::material::MatRead;
    /// # use pyrucast::models::damage::law::{self, DamageLaw};
    /// # use pyrucast::models::continuum::elastic;
    /// # let coords = Handle::new(Coords::new(2).unwrap());
    /// # let n: Vec<Node> = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]
    /// #     .iter().map(|p| Node::create_in(coords.clone(), p).unwrap()).collect();
    /// # let mut sm = SubMesh::new(coords.clone(), ElementType::TRI3);
    /// # sm.add_cell(&[n[0].id(), n[1].id(), n[2].id()]).unwrap();
    /// # let fes = FiniteElementSpace::lagrange1(&Mesh::from_submesh(sm)).unwrap();
    /// # let materiau = SubElementField::from_uniform_per_component(
    /// #     fes.get(0).unwrap(), vec!["E".into(), "nu".into(), "eps_d0".into(), "A_t".into(), "B_t".into(), "A_c".into(), "B_c".into()], &[30000.0, 0.2, 0.0001, 0.8, 20000.0, 1.4, 1850.0]).unwrap();
    /// # let idx_mat: Vec<u32> = (0..materiau.point_values(0, 0).unwrap().len() as u32).collect();
    /// # let opt_mat = [pyrucast::containers::field::ABSENT_COMPONENT; 8];
    /// # let mat = MatRead::new(materiau.point_values(0, 0).unwrap(), &idx_mat, &[]);
    /// assert_eq!(DamageLaw::ALL, [DamageLaw::Mazars, DamageLaw::DamageTc, DamageLaw::SicSic]);
    /// # Ok::<(), pyrucast::PyrucastError>(())
    /// ```
    pub const ALL: [DamageLaw; 3] = [Self::Mazars, Self::DamageTc, Self::SicSic];

    /// The material components this law requires.
    ///
    /// ```
    /// # use pyrucast::aggregate::Aggregate;
    /// # use pyrucast::atoms::{ElementType, Node};
    /// # use pyrucast::containers::element_field::SubElementField;
    /// # use pyrucast::containers::finite_element_space::FiniteElementSpace;
    /// # use pyrucast::containers::mesh::{Mesh, SubMesh};
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # use pyrucast::models::damage::{self};
    /// # use pyrucast::models::continuum::material::MatRead;
    /// # use pyrucast::models::damage::law::{self, DamageLaw};
    /// # use pyrucast::models::continuum::elastic;
    /// # let coords = Handle::new(Coords::new(2).unwrap());
    /// # let n: Vec<Node> = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]
    /// #     .iter().map(|p| Node::create_in(coords.clone(), p).unwrap()).collect();
    /// # let mut sm = SubMesh::new(coords.clone(), ElementType::TRI3);
    /// # sm.add_cell(&[n[0].id(), n[1].id(), n[2].id()]).unwrap();
    /// # let fes = FiniteElementSpace::lagrange1(&Mesh::from_submesh(sm)).unwrap();
    /// # let materiau = SubElementField::from_uniform_per_component(
    /// #     fes.get(0).unwrap(), vec!["E".into(), "nu".into(), "eps_d0".into(), "A_t".into(), "B_t".into(), "A_c".into(), "B_c".into()], &[30000.0, 0.2, 0.0001, 0.8, 20000.0, 1.4, 1850.0]).unwrap();
    /// # let idx_mat: Vec<u32> = (0..materiau.point_values(0, 0).unwrap().len() as u32).collect();
    /// # let opt_mat = [pyrucast::containers::field::ABSENT_COMPONENT; 8];
    /// # let mat = MatRead::new(materiau.point_values(0, 0).unwrap(), &idx_mat, &[]);
    /// // Mazars: one threshold and two branches. SiC/SiC also carries the
    /// // weaving axes, hence **more components in 3-D than in 2-D**.
    /// assert!(DamageLaw::Mazars.material_components(2).contains(&"eps_d0"));
    /// assert!(DamageLaw::SicSic.material_components(3).len()
    ///         > DamageLaw::SicSic.material_components(2).len());
    /// # Ok::<(), pyrucast::PyrucastError>(())
    /// ```
    pub fn material_components(self, space_dim: usize) -> &'static [&'static str] {
        self.as_law().material_components(space_dim)
    }

    /// The law's internal variables, beyond the reported `damage`.
    ///
    /// ```
    /// # use pyrucast::aggregate::Aggregate;
    /// # use pyrucast::atoms::{ElementType, Node};
    /// # use pyrucast::containers::element_field::SubElementField;
    /// # use pyrucast::containers::finite_element_space::FiniteElementSpace;
    /// # use pyrucast::containers::mesh::{Mesh, SubMesh};
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # use pyrucast::models::damage::{self};
    /// # use pyrucast::models::continuum::material::MatRead;
    /// # use pyrucast::models::damage::law::{self, DamageLaw};
    /// # use pyrucast::models::continuum::elastic;
    /// # let coords = Handle::new(Coords::new(2).unwrap());
    /// # let n: Vec<Node> = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]
    /// #     .iter().map(|p| Node::create_in(coords.clone(), p).unwrap()).collect();
    /// # let mut sm = SubMesh::new(coords.clone(), ElementType::TRI3);
    /// # sm.add_cell(&[n[0].id(), n[1].id(), n[2].id()]).unwrap();
    /// # let fes = FiniteElementSpace::lagrange1(&Mesh::from_submesh(sm)).unwrap();
    /// # let material = SubElementField::from_uniform_per_component(
    /// #     fes.get(0).unwrap(), vec!["E".into(), "nu".into(), "eps_d0".into(), "A_t".into(), "B_t".into(), "A_c".into(), "B_c".into()], &[30000.0, 0.2, 0.0001, 0.8, 20000.0, 1.4, 1850.0]).unwrap();
    /// # let idx_mat: Vec<u32> = (0..material.point_values(0, 0).unwrap().len() as u32).collect();
    /// # let opt_mat = [pyrucast::containers::field::ABSENT_COMPONENT; 8];
    /// # let mat = MatRead::new(material.point_values(0, 0).unwrap(), &idx_mat, &[]);
    /// // The law's state, beyond the `damage` reported for visualization.
    /// assert_eq!(DamageLaw::Mazars.internal_names(), vec!["kappa".to_string()]);
    /// // Damage-TC carries four: two thresholds and two damages.
    /// assert_eq!(DamageLaw::DamageTc.internal_names().len(), 4);
    /// # Ok::<(), pyrucast::PyrucastError>(())
    /// ```
    pub fn internal_names(self) -> Vec<String> {
        self.as_law().internal_names()
    }

    /// One step of the law, at a Gauss point.
    ///
    /// ```
    /// # use pyrucast::aggregate::Aggregate;
    /// # use pyrucast::atoms::{ElementType, Node};
    /// # use pyrucast::containers::element_field::SubElementField;
    /// # use pyrucast::containers::finite_element_space::FiniteElementSpace;
    /// # use pyrucast::containers::mesh::{Mesh, SubMesh};
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # use pyrucast::models::damage::{self};
    /// # use pyrucast::models::continuum::material::MatRead;
    /// # use pyrucast::models::damage::law::{self, DamageLaw};
    /// # use pyrucast::models::continuum::elastic;
    /// # let coords = Handle::new(Coords::new(2).unwrap());
    /// # let n: Vec<Node> = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]
    /// #     .iter().map(|p| Node::create_in(coords.clone(), p).unwrap()).collect();
    /// # let mut sm = SubMesh::new(coords.clone(), ElementType::TRI3);
    /// # sm.add_cell(&[n[0].id(), n[1].id(), n[2].id()]).unwrap();
    /// # let fes = FiniteElementSpace::lagrange1(&Mesh::from_submesh(sm)).unwrap();
    /// # let materiau = SubElementField::from_uniform_per_component(
    /// #     fes.get(0).unwrap(), vec!["E".into(), "nu".into(), "eps_d0".into(), "A_t".into(), "B_t".into(), "A_c".into(), "B_c".into()], &[30000.0, 0.2, 0.0001, 0.8, 20000.0, 1.4, 1850.0]).unwrap();
    /// # let idx_mat: Vec<u32> = (0..materiau.point_values(0, 0).unwrap().len() as u32).collect();
    /// # let opt_mat = [pyrucast::containers::field::ABSENT_COMPONENT; 8];
    /// # let mat = MatRead::new(materiau.point_values(0, 0).unwrap(), &idx_mat, &[]);
    /// // Below the `eps_d0` threshold, nothing is damaged.
    /// let petit = [1e-5, 0.0, 0.0, 0.0, 0.0, 0.0];
    /// let u = DamageLaw::Mazars.update(&petit, &[0.0, 0.0], &mat, 2)?;
    /// assert_eq!(u.damage, 0.0);
    ///
    /// // Beyond it, damage grows and the stress is **degraded**: it falls below
    /// // the corresponding elastic stress.
    /// let grand = [1e-3, 0.0, 0.0, 0.0, 0.0, 0.0];
    /// let u = DamageLaw::Mazars.update(&grand, &[0.0, 0.0], &mat, 2)?;
    /// assert!(u.damage > 0.0 && u.damage < 1.0);
    /// let (lambda, mu) = elastic::lame(30_000.0, 0.2);
    /// assert!(u.sigma[0] < elastic::elastic_stress(&grand, lambda, mu)[0]);
    /// # Ok::<(), pyrucast::PyrucastError>(())
    /// ```
    pub fn update(
        self,
        eps: &[f64; 6],
        start: &[f64],
        mat: &MatRead,
        space_dim: usize,
    ) -> Result<DamageUpdate> {
        self.as_law().update(eps, start, mat, space_dim)
    }
}

impl crate::named::Named for DamageLaw {
    const LABEL: &'static str = "damage law";
    const VALUES: &'static [Self] = &Self::ALL;

    fn name(self) -> &'static str {
        DamageLaw::name(self)
    }
}

impl std::fmt::Display for DamageLaw {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}

/// What a damage law returns for one Gauss point.
///
/// ```
/// # use pyrucast::aggregate::Aggregate;
/// # use pyrucast::atoms::{ElementType, Node};
/// # use pyrucast::containers::element_field::SubElementField;
/// # use pyrucast::containers::finite_element_space::FiniteElementSpace;
/// # use pyrucast::containers::mesh::{Mesh, SubMesh};
/// # use pyrucast::coords::Coords;
/// # use pyrucast::handle::Handle;
/// # use pyrucast::models::damage::{self};
/// # use pyrucast::models::continuum::material::MatRead;
/// # use pyrucast::models::damage::law::{self, DamageLaw};
/// # use pyrucast::models::continuum::elastic;
/// # let coords = Handle::new(Coords::new(2).unwrap());
/// # let n: Vec<Node> = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]
/// #     .iter().map(|p| Node::create_in(coords.clone(), p).unwrap()).collect();
/// # let mut sm = SubMesh::new(coords.clone(), ElementType::TRI3);
/// # sm.add_cell(&[n[0].id(), n[1].id(), n[2].id()]).unwrap();
/// # let fes = FiniteElementSpace::lagrange1(&Mesh::from_submesh(sm)).unwrap();
/// # let materiau = SubElementField::from_uniform_per_component(
/// #     fes.get(0).unwrap(), vec!["E".into(), "nu".into(), "eps_d0".into(), "A_t".into(), "B_t".into(), "A_c".into(), "B_c".into()], &[30000.0, 0.2, 0.0001, 0.8, 20000.0, 1.4, 1850.0]).unwrap();
/// # let idx_mat: Vec<u32> = (0..materiau.point_values(0, 0).unwrap().len() as u32).collect();
/// # let opt_mat = [pyrucast::containers::field::ABSENT_COMPONENT; 8];
/// # let mat = MatRead::new(materiau.point_values(0, 0).unwrap(), &idx_mat, &[]);
/// // `damage` is a **summary** for visualization; the state is `vars`.
/// // A law with several damages reports the worst one there.
/// let u = DamageLaw::Mazars.update(&[1e-3, 0.0, 0.0, 0.0, 0.0, 0.0], &[0.0, 0.0], &mat, 2)?;
/// assert_eq!(u.internal().len(), DamageLaw::Mazars.internal_names().len());
/// # Ok::<(), pyrucast::PyrucastError>(())
/// ```
pub struct DamageUpdate {
    /// The degraded stress, full 3-D Voigt.
    pub sigma: [f64; 6],
    /// A scalar summary of the damage, for visualisation. The **state** is
    /// `vars`; a law with several damages reports the worst here.
    pub damage: f64,
    /// The law's internal variables, in [`DamageLaw::internal_names`] order.
    pub vars: [f64; MAX_INTERNAL_VARS],
    /// How many of `vars` this law actually carries — the rest is padding.
    pub n_vars: usize,
}

impl DamageUpdate {
    /// An update carrying `vars` as its history.
    ///
    /// Fixed-size and on the **stack**: a damage law runs at every Gauss point
    /// of every cell, so a `Vec` here was one allocation per point for a
    /// handful of numbers.
    ///
    /// ```
    /// # use pyrucast::models::damage::law::DamageUpdate;
    /// // A history of two variables, and nothing allocated to carry it.
    /// let u = DamageUpdate::new([0.0; 6], 0.4, &[1e-4, 0.4]);
    /// assert_eq!(u.damage, 0.4);
    /// assert_eq!(u.internal(), &[1e-4, 0.4]);
    /// ```
    pub fn new(sigma: [f64; 6], damage: f64, vars: &[f64]) -> Self {
        let mut v = [0.0_f64; MAX_INTERNAL_VARS];
        v[..vars.len()].copy_from_slice(vars);
        Self {
            sigma,
            damage,
            vars: v,
            n_vars: vars.len(),
        }
    }

    /// The history variables this update carries — the live prefix of `vars`.
    ///
    /// ```
    /// # use pyrucast::models::damage::law::DamageUpdate;
    /// // A law without history returns an empty slice of it, not a `Vec`.
    /// let u = DamageUpdate::new([0.0; 6], 0.0, &[]);
    /// assert!(u.internal().is_empty());
    /// ```
    pub fn internal(&self) -> &[f64] {
        &self.vars[..self.n_vars]
    }
}

/// Positive part `⟨x⟩₊ = max(x, 0)`.
///
/// ```
/// # use pyrucast::aggregate::Aggregate;
/// # use pyrucast::atoms::{ElementType, Node};
/// # use pyrucast::containers::element_field::SubElementField;
/// # use pyrucast::containers::finite_element_space::FiniteElementSpace;
/// # use pyrucast::containers::mesh::{Mesh, SubMesh};
/// # use pyrucast::coords::Coords;
/// # use pyrucast::handle::Handle;
/// # use pyrucast::models::damage::{self};
/// # use pyrucast::models::continuum::material::MatRead;
/// # use pyrucast::models::damage::law::{self, DamageLaw};
/// # use pyrucast::models::continuum::elastic;
/// # let coords = Handle::new(Coords::new(2).unwrap());
/// # let n: Vec<Node> = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]
/// #     .iter().map(|p| Node::create_in(coords.clone(), p).unwrap()).collect();
/// # let mut sm = SubMesh::new(coords.clone(), ElementType::TRI3);
/// # sm.add_cell(&[n[0].id(), n[1].id(), n[2].id()]).unwrap();
/// # let fes = FiniteElementSpace::lagrange1(&Mesh::from_submesh(sm)).unwrap();
/// # let materiau = SubElementField::from_uniform_per_component(
/// #     fes.get(0).unwrap(), vec!["E".into(), "nu".into(), "eps_d0".into(), "A_t".into(), "B_t".into(), "A_c".into(), "B_c".into()], &[30000.0, 0.2, 0.0001, 0.8, 20000.0, 1.4, 1850.0]).unwrap();
/// # let idx_mat: Vec<u32> = (0..materiau.point_values(0, 0).unwrap().len() as u32).collect();
/// # let opt_mat = [pyrucast::containers::field::ABSENT_COMPONENT; 8];
/// # let mat = MatRead::new(materiau.point_values(0, 0).unwrap(), &idx_mat, &[]);
/// // The positive part, which the laws use to separate tension
/// // et compression.
/// assert_eq!((law::pos(3.0), law::pos(-3.0)), (3.0, 0.0));
/// # Ok::<(), pyrucast::PyrucastError>(())
/// ```
pub fn pos(x: f64) -> f64 {
    x.max(0.0)
}
