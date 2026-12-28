//! Distributed load — the consistent nodal forces of a given density,
//! `f_i = ∫_Γ φ N_i dΓ`.
//!
//! Its whole term sits on the **right** of
//! `Σ f_int = Σ f_ext`: its derivative with respect to `u` is zero, so it
//! contributes to no matrix at all. It has a
//! [`fespace`](crate::models::SubModelKind::fespace) — it integrates on an FE
//! subspace and reads its density there — without being a
//! [`BehaviorSubModel`](crate::models::BehaviorSubModel): there is no law to evaluate, only a
//! given value to weight by the shape functions.
//!
//! As a sub-model it enters `r = Σ rᵢ` like every other term, and is archived
//! with the problem.
//!
//! The density lives in the material, named after the row it feeds — `phi_q`
//! for a heat source, `phi_f_x` for a traction. Uniform or varying per Gauss
//! point is the material field's business, not this physics'.
//!
//! **The normal mode** — the row named [`NORMAL`], `"n"` — is a pressure: the
//! density `phi_n` acts along the normal of the cell, `f_ia = ∫ φ n_a N_i dΓ`,
//! and feeds every displacement row of the target at once (`f_x`, `f_y`,
//! `f_z`). The normal is that of the **active** configuration: evaluated on a
//! configuration laid at `X + u`, the load follows the wall, with no stiffness
//! of its own.
//!
//! **On a beam** — a `HERMITE3` or `MODEL_EMBEDDED` space — the same integral
//! takes the shape functions of the beam, so a transverse density gives moments
//! beside the forces: `qL/2` and `±qL²/12`. That is [`BeamFlux`], which
//! [`SubModel::flux`] picks from the space. The density is a force per unit
//! length, as it is per unit area on a shell: it is never multiplied by the
//! section.

use crate::containers::element_field::SubElementField;
use crate::containers::finite_element_space::{QuadratureRule, SubFiniteElementSpace};
use crate::containers::model::{Model, SubModel};
use crate::error::{PyrucastError, Result};
use crate::handle::Handle;
use crate::models::beam::{guarded_span, load_into, Beam};
use crate::models::kernel::{require_nodal_basis, value_vector};
use crate::models::tensor::dual_name;
use crate::models::transfer::{owner_physics, physics_slice};
use crate::models::{owned_components, ElementLayout, KernelCell, Load, Physics, SubModelKind};
use serde::{Deserialize, Serialize};

/// The material component carrying the density of a distributed load, named
/// after the dual row it feeds.
///
/// ```
/// # use pyrucast::models::flux;
/// assert_eq!(flux::density_name("q"), "phi_q");
/// assert_eq!(flux::density_name("f_x"), "phi_f_x");
/// ```
pub fn density_name(dual: &str) -> String {
    format!("phi_{dual}")
}

/// The row name of the **normal** mode: a density along the normal of the cell,
/// feeding every displacement row of the target — a pressure.
///
/// ```
/// # use pyrucast::models::flux;
/// assert_eq!(flux::NORMAL, "n");
/// assert_eq!(flux::density_name(flux::NORMAL), "phi_n");
/// ```
pub const NORMAL: &str = "n";

/// The normal mode needs a normal: refuses a `fespace` whose cells are not one
/// dimension below the space.
fn require_boundary(fespace: &Handle<SubFiniteElementSpace>) -> Result<()> {
    let (space_dim, ref_dim) = {
        let s = fespace.read();
        (s.space_dim(), s.ref_dim())
    };
    if ref_dim + 1 != space_dim {
        return Err(PyrucastError::Message(format!(
            "Flux: the normal mode needs a boundary — cells of dimension {} in a \
             {space_dim}-D space — and these are of dimension {ref_dim}",
            space_dim.saturating_sub(1)
        )));
    }
    Ok(())
}

/// A distributed load on one FE subspace: `∫ φ N dΓ`, into one dual row.
///
/// ```
/// # use pyrucast::models::symmetry::MaterialSymmetry;
/// # use pyrucast::aggregate::Aggregate;
/// # use pyrucast::atoms::{ElementType, Node};
/// # use pyrucast::containers::finite_element_space::FiniteElementSpace;
/// # use pyrucast::containers::mesh::{Mesh, SubMesh};
/// # use pyrucast::coords::Coords;
/// # use pyrucast::handle::Handle;
/// # use pyrucast::models::flux::Flux;
/// # use pyrucast::models::{MatrixKind, Physics, SubModelKind};
/// # use pyrucast::ops::model;
/// # let coords = Handle::new(Coords::new(2).unwrap());
/// # let n: Vec<Node> = [[0.0, 0.0], [1.0, 0.0]]
/// #     .iter().map(|p| Node::create_in(coords.clone(), p).unwrap()).collect();
/// # let mut sm = SubMesh::new(coords.clone(), ElementType::SEG2);
/// # sm.add_cell(&[n[0].id(), n[1].id()]).unwrap();
/// # let fes = FiniteElementSpace::lagrange1(&Mesh::from_submesh(sm)).unwrap();
/// # let zone = fes.get(0).unwrap();
/// // The target: the model being loaded. It is the one that owns the "q" row.
/// let target = model::heat_conduction(&fes, MaterialSymmetry::Isotropic)?;
/// let load = Flux::new(zone, &target, "q")?;
/// // A load has no primal: it writes into the dual row of another physics
/// // and introduces no unknown.
/// assert!(load.primal_vars().is_empty());
/// assert_eq!(load.dual_vars(), vec!["q".to_string()]);
/// // Its derivative is zero: no matrix, of any kind.
/// assert!(load.matrices().is_empty());
/// assert_eq!(load.material_components(), vec!["phi_q".to_string()]);
/// # Ok::<(), pyrucast::PyrucastError>(())
/// ```
#[derive(Clone, Serialize, Deserialize)]
pub struct Flux {
    fespace: Handle<SubFiniteElementSpace>,
    dual: String,
    physics: Physics,
    /// The rows a normal-mode load feeds — every displacement row of its space
    /// — or empty for a load feeding its one row `dual`.
    normal_rows: Vec<String>,
}

impl Flux {
    /// Build a distributed load on `fespace`, feeding the `dual` row.
    ///
    /// `target` is the model this load feeds. The nature of the load cannot be
    /// deduced from the row name — the caller chooses it freely — but the model
    /// being loaded knows it: the sub-model that declares `dual` gives both the
    /// physics and the proof that the row is assembled by someone.
    ///
    /// ```
    /// # use pyrucast::models::symmetry::MaterialSymmetry;
    /// # use pyrucast::aggregate::Aggregate;
    /// # use pyrucast::atoms::{ElementType, Node};
    /// # use pyrucast::containers::finite_element_space::FiniteElementSpace;
    /// # use pyrucast::containers::mesh::{Mesh, SubMesh};
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # use pyrucast::models::flux::Flux;
    /// # use pyrucast::models::{Physics, SubModelKind};
    /// # use pyrucast::ops::model;
    /// # let coords = Handle::new(Coords::new(2).unwrap());
    /// # let n: Vec<Node> = [[0.0, 0.0], [1.0, 0.0]]
    /// #     .iter().map(|p| Node::create_in(coords.clone(), p).unwrap()).collect();
    /// # let mut sm = SubMesh::new(coords.clone(), ElementType::SEG2);
    /// # sm.add_cell(&[n[0].id(), n[1].id()]).unwrap();
    /// # let mesh = Mesh::from_submesh(sm);
    /// # let fes = FiniteElementSpace::lagrange1(&mesh).unwrap();
    /// # let zone = fes.get(0).unwrap();
    /// # let target = model::heat_conduction(&fes, MaterialSymmetry::Isotropic)?;
    /// assert!(Flux::new(zone.clone(), &target, "q").is_ok());
    /// // An empty dual row designates nothing: refused at construction.
    /// assert!(Flux::new(zone.clone(), &target, "").is_err());
    /// // A row the target does not assemble either: that is the whole point
    /// // of receiving the loaded model.
    /// assert!(Flux::new(zone.clone(), &target, "f_x").is_err());
    /// // The space of a beam does not interpolate with one value per node:
    /// // refused at construction. A beam is loaded by `BeamFlux`.
    /// # use pyrucast::atoms::Interpolation;
    /// let beam = FiniteElementSpace::new(&mesh, Interpolation::ModelEmbedded).unwrap();
    /// assert!(Flux::new(beam.get(0).unwrap(), &target, "q").is_err());
    /// // The normal mode feeds displacement rows, which a thermal target lacks.
    /// assert!(Flux::new(zone, &target, "n").is_err());
    /// # Ok::<(), pyrucast::PyrucastError>(())
    /// ```
    pub fn new(fespace: Handle<SubFiniteElementSpace>, target: &Model, dual: &str) -> Result<Self> {
        if dual.is_empty() {
            return Err(PyrucastError::Message(
                "Flux: name the dual row this load feeds, e.g. \"q\" for a heat source or \
                 \"f_x\" for a traction"
                    .into(),
            ));
        }
        // The normal mode feeds every displacement row of the space, along the
        // normal of a cell one dimension below it — both settled here.
        let normal_rows: Vec<String> = if dual == NORMAL {
            require_boundary(&fespace)?;
            let space_dim = fespace.read().space_dim();
            (0..space_dim).map(dual_name).collect()
        } else {
            Vec::new()
        };
        // The load's kind is that of the term it loads. The row's name does not give
        // it — the user picks it freely — but the loaded model does: we look for the
        // sub-model that owns that dual.
        // A row nobody assembles is an error.
        let feeds: Vec<String> = if normal_rows.is_empty() {
            vec![dual.to_string()]
        } else {
            normal_rows.clone()
        };
        let physics = owner_physics(target, |sub| {
            let duals = sub.as_kind().dual_vars();
            feeds.iter().all(|row| duals.contains(row))
        })
        .ok_or_else(|| {
            PyrucastError::Message(format!(
                "Flux: {feeds:?} — not dual rows of the model it loads, which declares {:?}",
                target.dual_vars()
            ))
        })?;
        // A distributed load weights by the field's shape functions, one value per
        // node, which a beam's space (`HERMITE3`, `MODEL_EMBEDDED`) does not have.
        require_nodal_basis(&fespace, "Flux")?;
        Ok(Self {
            fespace,
            dual: dual.to_string(),
            physics,
            normal_rows,
        })
    }

    /// The rows this load feeds: `dual`, or every displacement row in the
    /// normal mode.
    fn rows(&self) -> Vec<String> {
        if self.normal_rows.is_empty() {
            vec![self.dual.clone()]
        } else {
            self.normal_rows.clone()
        }
    }
}

impl SubModelKind for Flux {
    /// None: a load introduces no unknown. It writes into a row it does not
    /// own — the dual of the physics it loads — which is what makes it a term
    /// with a target rather than one of its own.
    fn primal_vars(&self) -> Vec<String> {
        Vec::new()
    }

    fn dual_vars(&self) -> Vec<String> {
        self.rows()
    }

    fn physics(&self) -> &'static [Physics] {
        physics_slice(self.physics)
    }

    fn load(&self) -> Load {
        Load::Cells
    }

    /// `f_i = Σ_g φ(g) N_i(g) |J|_g w_g` — the consistent nodal load, weighted
    /// by the shape functions rather than split evenly.
    fn external_force_element(
        &self,
        cells: &[KernelCell],
        material: &SubElementField,
        lay: &ElementLayout,
        fe: &mut [f64],
    ) -> Result<()> {
        let cell = &cells[0];
        let geom = &cell.geom;
        let phi = lay.material[0];
        if !self.normal_rows.is_empty() {
            return normal_load(cell, material, phi, fe);
        }
        value_vector(cell, |g, _| material.row(geom.cell, g)[phi], fe);
        Ok(())
    }

    fn label(&self) -> &'static str {
        "Flux"
    }

    /// The nature of the load.
    fn detail(&self) -> String {
        self.physics.name().to_string()
    }

    fn fespace(&self) -> Option<&Handle<SubFiniteElementSpace>> {
        Some(&self.fespace)
    }

    fn laid_on(
        &self,
        fespace: Handle<SubFiniteElementSpace>,
        _facing: Option<Handle<SubFiniteElementSpace>>,
    ) -> Option<SubModel> {
        Some(SubModel::Flux(Self {
            fespace,
            ..self.clone()
        }))
    }

    /// The density, named after the row it feeds — `phi_q`, `phi_f_x`. Required:
    /// a load whose density nobody supplied is not a load of zero, it is a
    /// mistake, and it says so at assembly.
    fn material_components(&self) -> Vec<String> {
        vec![density_name(&self.dual)]
    }
}

/// A distributed load on one subspace of a beam: `∫ Nᵀ q dx`, `N` being the
/// shape functions of the beam. A force also loads the moments.
///
/// ```
/// # use pyrucast::aggregate::Aggregate;
/// # use pyrucast::atoms::{ElementType, Interpolation, Node};
/// # use pyrucast::containers::finite_element_space::FiniteElementSpace;
/// # use pyrucast::containers::mesh::{Mesh, SubMesh};
/// # use pyrucast::coords::Coords;
/// # use pyrucast::handle::Handle;
/// # use pyrucast::models::flux::BeamFlux;
/// # use pyrucast::models::SubModelKind;
/// # use pyrucast::ops::model;
/// # let coords = Handle::new(Coords::new(2).unwrap());
/// # let n: Vec<Node> = [[0.0, 0.0], [2.0, 0.0]]
/// #     .iter().map(|p| Node::create_in(coords.clone(), p).unwrap()).collect();
/// # let mut sm = SubMesh::new(coords.clone(), ElementType::SEG2);
/// # sm.add_cell(&[n[0].id(), n[1].id()]).unwrap();
/// # let mesh = Mesh::from_submesh(sm);
/// let hermite = FiniteElementSpace::new(&mesh, Interpolation::Hermite3)?;
/// let load = BeamFlux::new(hermite.get(0)?, &model::bernoulli(&hermite)?, "f_y")?;
/// // One row is named, every row of the beam is written.
/// assert_eq!(load.dual_vars(), ["f_x", "f_y", "m_z"]);
/// assert_eq!(load.material_components(), ["phi_f_y"]);
/// // With shear the shape functions depend on the material, through Φ.
/// let embedded = FiniteElementSpace::new(&mesh, Interpolation::ModelEmbedded)?;
/// let load = BeamFlux::new(embedded.get(0)?, &model::timoshenko(&embedded)?, "f_y")?;
/// assert_eq!(load.material_components(), ["E", "G", "I", "A_s", "phi_f_y"]);
/// # Ok::<(), pyrucast::PyrucastError>(())
/// ```
#[derive(Clone, Serialize, Deserialize)]
pub struct BeamFlux {
    /// The beam of the loaded cells: their space, and its shape functions.
    beam: Beam,
    dual: String,
    /// The position of `dual` among the rows of the beam; `None` for a load
    /// along the normal of the cell.
    row: Option<usize>,
}

impl BeamFlux {
    /// Build a distributed load on `fespace`, the space of a beam, feeding the
    /// `dual` row of the beams of `target`: a force, a couple, or
    /// [`NORMAL`] in the plane. `fespace` may cover a part of these beams only.
    ///
    /// ```
    /// # use pyrucast::aggregate::Aggregate;
    /// # use pyrucast::atoms::{ElementType, Interpolation, Node};
    /// # use pyrucast::containers::finite_element_space::FiniteElementSpace;
    /// # use pyrucast::containers::mesh::{Mesh, SubMesh};
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # use pyrucast::models::flux::BeamFlux;
    /// # use pyrucast::ops::model;
    /// # let coords = Handle::new(Coords::new(2).unwrap());
    /// # let n: Vec<Node> = [[0.0, 0.0], [2.0, 0.0]]
    /// #     .iter().map(|p| Node::create_in(coords.clone(), p).unwrap()).collect();
    /// # let mut sm = SubMesh::new(coords.clone(), ElementType::SEG2);
    /// # sm.add_cell(&[n[0].id(), n[1].id()]).unwrap();
    /// # let mesh = Mesh::from_submesh(sm);
    /// let hermite = FiniteElementSpace::new(&mesh, Interpolation::Hermite3)?;
    /// let bernoulli = model::bernoulli(&hermite)?;
    /// assert!(BeamFlux::new(hermite.get(0)?, &bernoulli, "m_z").is_ok());
    /// // A row the beam does not assemble.
    /// assert!(BeamFlux::new(hermite.get(0)?, &bernoulli, "f_z").is_err());
    /// // A space of the other theory: its shape functions are not the target's.
    /// let embedded = FiniteElementSpace::new(&mesh, Interpolation::ModelEmbedded)?;
    /// assert!(BeamFlux::new(embedded.get(0)?, &bernoulli, "f_y").is_err());
    /// # Ok::<(), pyrucast::PyrucastError>(())
    /// ```
    pub fn new(fespace: Handle<SubFiniteElementSpace>, target: &Model, dual: &str) -> Result<Self> {
        let (interpolation, quadrature) = {
            let s = fespace.read();
            (s.interpolation(), s.quadrature())
        };
        let shear = interpolation.is_model_embedded();
        let beam = Beam::new(fespace, shear)?;
        // The shape functions are cubic: a single point would give `qL²/8`.
        if quadrature == QuadratureRule::Reduced {
            return Err(PyrucastError::Message(format!(
                "Flux: the {quadrature} quadrature does not integrate the shape functions of a \
                 beam, which are cubic. Load it on a {} space of the same mesh",
                QuadratureRule::Gauss
            )));
        }
        let loaded = target
            .into_iter()
            .any(|h| matches!(&*h.read(), SubModel::Beam(b) if b.shear == shear));
        if !loaded {
            return Err(PyrucastError::Message(format!(
                "Flux: this FE subspace is that of a {} beam, and the model it loads has none",
                beam.label()
            )));
        }
        let row = beam.model.dual().iter().position(|name| *name == dual);
        if dual == NORMAL {
            require_boundary(&beam.fespace)?;
        } else if row.is_none() {
            return Err(PyrucastError::Message(format!(
                "Flux: \"{dual}\" is not a dual row of the beam it loads, which declares {:?}",
                beam.model.dual()
            )));
        }
        Ok(Self {
            beam,
            dual: dual.to_string(),
            row,
        })
    }
}

impl SubModelKind for BeamFlux {
    /// None, as for [`Flux`].
    fn primal_vars(&self) -> Vec<String> {
        Vec::new()
    }

    /// Every row of the beam: a transverse force also loads the moments.
    fn dual_vars(&self) -> Vec<String> {
        self.beam.dual_vars()
    }

    fn physics(&self) -> &'static [Physics] {
        self.beam.physics()
    }

    fn load(&self) -> Load {
        Load::Cells
    }

    fn external_force_element(
        &self,
        cells: &[KernelCell],
        material: &SubElementField,
        lay: &ElementLayout,
        fe: &mut [f64],
    ) -> Result<()> {
        let geom = &cells[0].geom;
        let (xa, xb) = (geom.node_coord(0), geom.node_coord(1));
        let l = guarded_span(xa, xb, geom.cell, self.label())?;
        // The shape functions are those of the stiffness, which reads the
        // material at the first Gauss point.
        let row = material.row(geom.cell, 0);
        let ratios = self
            .beam
            .interpolation_ratios(|k| row[lay.material[k]], l)?;
        // The direction of the load, constant on a straight cell.
        let mut direction = [0.0_f64; 6];
        match self.row {
            Some(row) => direction[row] = 1.0,
            None => geom.normal(0, &mut direction[..geom.space_dim])?,
        }
        // The density closes the material contract.
        let phi = lay.material[lay.material.len() - 1];
        for g in 0..geom.n_gauss {
            let w = geom.det_j_w(g) * material.row(geom.cell, g)[phi];
            // The `SEG2` reference runs over [−1, 1], the beam's own functions
            // over [0, 1].
            let xi = 0.5 * (geom.gauss_xi(g)[0] + 1.0);
            load_into(
                self.beam.model,
                xa,
                xb,
                ratios,
                xi,
                &direction.map(|d| d * w),
                fe,
            );
        }
        Ok(())
    }

    /// The same name as on any other space.
    fn label(&self) -> &'static str {
        "Flux"
    }

    /// The nature of the load.
    fn detail(&self) -> String {
        self.physics()[0].name().to_string()
    }

    fn fespace(&self) -> Option<&Handle<SubFiniteElementSpace>> {
        Some(&self.beam.fespace)
    }

    fn laid_on(
        &self,
        fespace: Handle<SubFiniteElementSpace>,
        _facing: Option<Handle<SubFiniteElementSpace>>,
    ) -> Option<SubModel> {
        Some(SubModel::BeamFlux(Self {
            beam: Beam {
                fespace,
                ..self.beam.clone()
            },
            ..self.clone()
        }))
    }

    /// The density, named as for [`Flux`], after what the shape functions of the
    /// beam depend on: nothing without shear, the material of `Φ` with it.
    fn material_components(&self) -> Vec<String> {
        let mut names = owned_components(self.beam.interpolation_components());
        names.push(density_name(&self.dual));
        names
    }
}

/// The nodal forces of a density along the normal of the cell, `f_ia = ∫ φ n_a
/// N_i dΓ`, node-major (`fe[i * space_dim + a]`). The normal is the unit one of
/// the active configuration — `(t_y, −t_x)` for a segment of tangent `t`, the
/// cross product of the two tangents on a face — so the load follows whatever
/// geometry is active.
fn normal_load(
    cell: &KernelCell,
    material: &SubElementField,
    phi: usize,
    fe: &mut [f64],
) -> Result<()> {
    let geom = &cell.geom;
    let d = geom.space_dim;
    let mut normal = [0.0_f64; 3];
    for g in 0..geom.n_gauss {
        let w = geom.det_j_w(g) * material.row(geom.cell, g)[phi];
        if w == 0.0 {
            continue;
        }
        geom.normal(g, &mut normal[..d])?;
        let shape = cell.field.n(g);
        for i in 0..geom.n_nodes {
            for a in 0..d {
                fe[i * d + a] += shape[i] * normal[a] * w;
            }
        }
    }
    Ok(())
}

crate::physics_operator! {
    /// Distributed-load `Model` spanning **every** subspace of `fespace`, feeding
    /// the `dual` row of `target`; the density is supplied at assembly time, in
    /// the material, as `phi_<dual>`.
    ///
    /// The subspace comes first — it is what the operator sweeps — and the
    /// loaded model follows: a load owns no unknown of its own, so it is the
    /// target that says which physics the row belongs to, and that the row is
    /// assembled by someone at all.
    ///
    /// ```
    /// # use pyrucast::models::symmetry::MaterialSymmetry;
    /// # use pyrucast::aggregate::Aggregate;
    /// # use pyrucast::atoms::{ElementType, Node};
    /// # use pyrucast::containers::finite_element_space::FiniteElementSpace;
    /// # use pyrucast::containers::mesh::{Mesh, SubMesh};
    /// # use pyrucast::containers::model::Model;
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # use pyrucast::ops::model;
    /// # let coords = Handle::new(Coords::new(2).unwrap());
    /// # let n: Vec<Node> = [[0.0, 0.0], [1.0, 0.0]]
    /// #     .iter().map(|p| Node::create_in(coords.clone(), p).unwrap()).collect();
    /// # let mut sm = SubMesh::new(coords.clone(), ElementType::SEG2);
    /// # sm.add_cell(&[n[0].id(), n[1].id()]).unwrap();
    /// # let fes = FiniteElementSpace::lagrange1(&Mesh::from_submesh(sm)).unwrap();
    /// // A load distributed over the thermal model it feeds: that model owns the
    /// // "q" row, and gives its kind.
    /// let conduction = model::heat_conduction(&fes, MaterialSymmetry::Isotropic)?;
    /// let load = model::flux(&fes, &conduction, "q")?;
    /// assert_eq!(load.dual_vars(), vec!["q".to_string()]);
    /// assert!(load.primal_vars().is_empty());
    /// # Ok::<(), pyrucast::PyrucastError>(())
    /// ```
    pub fn flux(fespace, target, dual: &str) via SubModel::flux;
    python: "A distributed load: the consistent nodal forces `∫ φ N dΓ` of a density.\n\nIt brings no unknown and writes into the dual row of another physics, which\ngives it its kind and attests that the row is assembled by someone. Material:\n`phi_<dual>` — the density, uniform or varying per Gauss point. Its derivative\nwith respect to the solution is taken as **zero**: it feeds no matrix, only\nthe right-hand side, read by `pyrucast.node_field.external_forces`.\n\nA beam is loaded on its own space, `HERMITE3` or `MODEL_EMBEDDED`, by a\ndensity per unit length. Its shape functions then give the moments beside the\nforces, `qL/2` and `±qL²/12` for a uniform density, exactly; a density that\nvaries along the cell is approximated by its values at the Gauss points. The\nshape functions of a Timoshenko beam depend on `Φ = 12EI/(G·A_s·L²)`, so its\nload also reads `E, I, G, A_s` (`E, I_y, I_z, G, A_sy, A_sz` in 3-D).\n\n# Parameters\n\n- `fespace`: the FE space the density lives on.\n- `target`: the model it loads.\n- `dual`: the dual row of `target` to load (`\"q\"` for a heat source, `\"f_x\"`\n  for a traction, `\"m_z\"` for a couple along a beam). The row `\"n\"` is the\n  **normal** mode, a pressure: `phi_n` acts along the normal of the cell,\n  `∫ φ n N dΓ`, into every displacement row of `target`. The normal is\n  that of the active configuration — on a configuration laid at `X + u`\n  (`pyrucast.coords.displace_from`), the load follows the wall. For a contour\n  travelled counter-clockwise the normal of a segment points out of the\n  material: a pressure `p` pushing on the wall is then `phi_n = -p`.\n\n# Returns\n\nA `Model` with one sub-model per subspace of `fespace`.\n\n# Raises\n\n`RuntimeError` if `dual` is not a dual row of `target`, or on a\n`HERMITE3` or `MODEL_EMBEDDED` subspace when `target` has no beam of that\ninterpolation, or when its quadrature is `REDUCED`: one point does not integrate\nthe shape functions of a beam.\n\n# Notes\n\nA Lagrange space on the mesh of a beam gives the nodal forces only, `qL/2`,\nwithout the moments."
}
