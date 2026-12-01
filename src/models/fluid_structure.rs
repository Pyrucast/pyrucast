//! Fluid–structure coupling — the wet wall where an acoustic fluid meets a
//! structure.
//!
//! On the wetted surface Σ the fluid follows the wall, `∇φ·n = u·n`, and its
//! pressure loads it, `p n = ρω²φ n`. In the pressure–potential formulation of
//! [`acoustic_fluid`](crate::models::acoustic_fluid), both are one symmetric
//! term of the **mass**:
//!
//! ```text
//! M[u_a(i), φ(j)] = M[φ(j), u_a(i)] = ρ_f ∫_Σ N_i n_a N_j dΣ
//! ```
//!
//! with `n` the normal out of the fluid. No relation, no stiffness: the
//! kinematic condition holds weakly, as the natural condition of the fluid's
//! `φ` row.
//!
//! ## Two roles
//!
//! The coupling is built against two models: the **structure**, which gives
//! the displacements `u_x…u_d` — a shell, a solid, any mechanical model — and
//! the **fluid**, which gives `phi` and the side of the fluid. Each variable's
//! dual row is read on the model that owns it. Σ shares its nodes with both:
//! one geometry is enough, and the block couples the unknowns of the same
//! nodes.
//!
//! ## The normal is the model's
//!
//! The cells of Σ need no orientation of their own. Each one is found among
//! the outward faces of the fluid's cells
//! ([`oriented_facets`](mod@crate::ops::mesh::orient)), and its normal is turned
//! out of the fluid where it points in. A cell of Σ that is no face of the
//! fluid — a fluid meshed on nodes of its own — is refused.
//!
//! ## The density is the fluid's
//!
//! The material is `rho_fluid`, not `rho`: on a shell, Σ carries the shell's
//! own cells, and a component named `rho` would be the structure's.

use crate::atoms::NodeId;
use crate::containers::element_field::SubElementField;
use crate::containers::finite_element_space::SubFiniteElementSpace;
use crate::containers::matrix::{DofOrdering, Symmetry};
use crate::containers::mesh::SubMesh;
use crate::containers::model::{Model, SubModel};
use crate::dump::DumpOptions;
use crate::error::{PyrucastError, Result};
use crate::handle::Handle;
use crate::models::acoustic_fluid::POTENTIAL;
use crate::models::kernel::MAX_CELL_DOFS;
use crate::models::tensor::primal_name;
use crate::models::{
    CellGeom, Contribution, Domain, ElementLayout, MatrixKind, MatrixLayout, Physics, SubModelKind,
};
use crate::ops::mesh::orient::{facet_sign, oriented_facets};
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};

/// The material of the wall: the density of the fluid.
///
/// ```
/// # use pyrucast::models::fluid_structure;
/// assert_eq!(fluid_structure::FLUID_DENSITY, "rho_fluid");
/// ```
pub const FLUID_DENSITY: &str = "rho_fluid";

/// One coupled unknown and the dual row its own model assembles it in.
#[derive(Clone, Serialize, Deserialize)]
struct Coupled {
    variable: String,
    dual: String,
}

/// The coupling of an acoustic fluid and a structure on their shared wall Σ:
/// the symmetric mass block `ρ_f ∫_Σ N n N` between `u_x…u_d` and `phi`.
///
/// ```
/// # use pyrucast::aggregate::Aggregate;
/// # use pyrucast::atoms::{ElementType, Node};
/// # use pyrucast::containers::finite_element_space::FiniteElementSpace;
/// # use pyrucast::containers::mesh::{Mesh, SubMesh};
/// # use pyrucast::coords::Coords;
/// # use pyrucast::handle::Handle;
/// # use pyrucast::models::fluid_structure::FluidStructure;
/// # use pyrucast::models::shell::ShellFormulation;
/// # use pyrucast::models::symmetry::MaterialSymmetry;
/// # use pyrucast::models::{Domain, SubModelKind};
/// # use pyrucast::ops::{mesh, model};
/// # let coords = Handle::new(Coords::new(3).unwrap());
/// # let n: Vec<Node> = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]
/// #     .iter().map(|p| Node::create_in(coords.clone(), p).unwrap()).collect();
/// # let mut sm = SubMesh::new(coords.clone(), ElementType::TRI3);
/// # sm.add_cell(&n.iter().map(|x| x.id()).collect::<Vec<_>>())?;
/// // A triangle of plate, and the air below it, on the plate's own nodes.
/// let plate = Mesh::from_submesh(sm);
/// let air = mesh::extrude(&plate, &[0.0, 0.0, -1.0], 1, None)?;
/// let table = model::shell(
///     &FiniteElementSpace::lagrange1(&plate)?, ShellFormulation::Kirchhoff,
///     MaterialSymmetry::Isotropic)?;
/// let fluid = model::acoustic_fluid(&FiniteElementSpace::lagrange1(&air)?)?;
/// let wall = FiniteElementSpace::lagrange1(&plate)?;
/// let coupling = FluidStructure::new(wall.get(0)?, &table, &fluid)?;
/// assert_eq!(coupling.primal_vars(), ["u_x", "u_y", "u_z", "phi"]);
/// assert_eq!(coupling.material_components(), ["rho_fluid"]);
/// # Ok::<(), pyrucast::PyrucastError>(())
/// ```
#[derive(Clone, Serialize, Deserialize)]
pub struct FluidStructure {
    /// One zone of Σ, the wetted surface: where `ρ_f ∫ N n N` is integrated.
    pub(crate) fespace: Handle<SubFiniteElementSpace>,
    /// The nodes of Σ (POI1 companion): rows and columns of the block.
    pub(crate) support: Handle<SubMesh>,
    /// `u_x…u_d` with their duals read on the structure, then `phi` with its
    /// dual read on the fluid.
    components: Vec<Coupled>,
    /// Per cell of Σ: true where the cell's normal points into the fluid.
    reversed: Vec<bool>,
}

impl FluidStructure {
    /// The coupling on the zone `fespace` of Σ between `structure` and
    /// `fluid`. Errors unless the cells are a boundary (one dimension below
    /// the space), `structure` carries the displacements and every node of Σ
    /// carries them, `fluid` carries `phi`, and every cell of Σ is the face of
    /// exactly one cell of the fluid.
    ///
    /// ```
    /// # use pyrucast::aggregate::Aggregate;
    /// # use pyrucast::atoms::{ElementType, Node};
    /// # use pyrucast::containers::finite_element_space::FiniteElementSpace;
    /// # use pyrucast::containers::mesh::{Mesh, SubMesh};
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # use pyrucast::models::fluid_structure::FluidStructure;
    /// # use pyrucast::models::shell::ShellFormulation;
    /// # use pyrucast::models::symmetry::MaterialSymmetry;
    /// # use pyrucast::ops::{mesh, model};
    /// # let coords = Handle::new(Coords::new(3).unwrap());
    /// # let n: Vec<Node> = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]
    /// #     .iter().map(|p| Node::create_in(coords.clone(), p).unwrap()).collect();
    /// # let mut sm = SubMesh::new(coords.clone(), ElementType::TRI3);
    /// # sm.add_cell(&n.iter().map(|x| x.id()).collect::<Vec<_>>())?;
    /// let plate = Mesh::from_submesh(sm);
    /// let table = model::shell(
    ///     &FiniteElementSpace::lagrange1(&plate)?, ShellFormulation::Kirchhoff,
    ///     MaterialSymmetry::Isotropic)?;
    /// // Air meshed on nodes of its own, a copy of the plate moved by nothing:
    /// // the wall is no face of it, and nothing would couple.
    /// let copy = mesh::translate(&plate, &[0.0, 0.0, 0.0])?;
    /// let air = mesh::extrude(&copy, &[0.0, 0.0, -1.0], 1, None)?;
    /// let fluid = model::acoustic_fluid(&FiniteElementSpace::lagrange1(&air)?)?;
    /// let wall = FiniteElementSpace::lagrange1(&plate)?;
    /// assert!(FluidStructure::new(wall.get(0)?, &table, &fluid).is_err());
    /// // The roles are not interchangeable: the fluid has no displacements.
    /// assert!(FluidStructure::new(wall.get(0)?, &fluid, &table).is_err());
    /// # Ok::<(), pyrucast::PyrucastError>(())
    /// ```
    pub fn new(
        fespace: Handle<SubFiniteElementSpace>,
        structure: &Model,
        fluid: &Model,
    ) -> Result<Self> {
        let (submesh, space_dim, ref_dim) = {
            let s = fespace.read();
            (s.submesh(), s.space_dim(), s.ref_dim())
        };
        if ref_dim + 1 != space_dim {
            return Err(PyrucastError::Message(format!(
                "FluidStructure: the wall is a boundary — expected {}-D cells in a {space_dim}-D \
                 space, got {ref_dim}-D cells",
                space_dim.saturating_sub(1)
            )));
        }
        // The displacements, one per space dimension, their rows on the
        // structure; the potential, its row on the fluid.
        let mut components = Vec::with_capacity(space_dim + 1);
        for variable in (0..space_dim).map(primal_name) {
            let dual = structure.dual_of(&variable).ok_or_else(|| {
                PyrucastError::Message(format!(
                    "FluidStructure: the structure has no displacement `{variable}` — it \
                     declares {:?}",
                    structure.primal_vars()
                ))
            })?;
            components.push(Coupled { variable, dual });
        }
        let dual = fluid.dual_of(POTENTIAL).ok_or_else(|| {
            PyrucastError::Message(format!(
                "FluidStructure: the fluid has no potential `{POTENTIAL}` — it declares {:?}",
                fluid.primal_vars()
            ))
        })?;
        components.push(Coupled {
            variable: POTENTIAL.to_string(),
            dual,
        });
        let reversed = orientation(&submesh, fluid)?;
        on_structure(&submesh, structure, &components[0].variable)?;
        let support = SubMesh::to_poi1(&submesh);
        Ok(Self {
            fespace,
            support,
            components,
            reversed,
        })
    }

    /// The block: rows the duals, columns the unknowns, on the nodes of Σ.
    fn layout(&self) -> MatrixLayout {
        MatrixLayout {
            fespaces: vec![self.fespace.clone()],
            support: self.support.clone(),
            dual_vars: self.components.iter().map(|c| c.dual.clone()).collect(),
            primal_vars: self.components.iter().map(|c| c.variable.clone()).collect(),
            ordering: DofOrdering::NodesThenVars,
            symmetry: Symmetry::Full,
        }
    }
}

/// The cells of the sub-models of `model` that carry `variable`, each with its
/// element type: what a wall is checked and oriented against.
fn cells_carrying(model: &Model, variable: &str) -> Vec<Handle<SubMesh>> {
    let mut meshes = Vec::new();
    for h in model {
        let sub = h.read();
        let kind = sub.as_kind();
        if !kind.primal_vars().iter().any(|v| v == variable) {
            continue;
        }
        if let Some(domain) = kind.as_domain() {
            meshes.push(domain.material_fespace().read().submesh());
        }
    }
    meshes
}

/// Per cell of the wall, whether its normal points into the fluid: each cell
/// is looked up among the outward faces of the cells of `fluid` that carry
/// the potential, by its corners. Errors on a cell that is the face of no
/// fluid cell, or of two.
fn orientation(wall: &Handle<SubMesh>, fluid: &Model) -> Result<Vec<bool>> {
    // Each face of the fluid: its outward sign, or `None` once a second cell
    // claims it (a face inside the fluid).
    let mut faces: HashMap<Vec<NodeId>, Option<i8>> = HashMap::new();
    for mesh in cells_carrying(fluid, POTENTIAL) {
        let sm = mesh.read();
        let element = sm.element_type();
        for cell in sm.connectivity().chunks(element.nodes_per_cell()) {
            for (key, sign) in oriented_facets(element, cell) {
                faces
                    .entry(key)
                    .and_modify(|seen| *seen = None)
                    .or_insert(Some(sign));
            }
        }
    }
    let sm = wall.read();
    let element = sm.element_type();
    let corners = element.as_kind().corner_count();
    let mut reversed = Vec::with_capacity(sm.cell_count());
    for (k, cell) in sm
        .connectivity()
        .chunks(element.nodes_per_cell())
        .enumerate()
    {
        let own = &cell[..corners];
        let mut key = own.to_vec();
        key.sort_unstable();
        match faces.get(&key) {
            Some(Some(outward)) => reversed.push(facet_sign(own) != *outward),
            Some(None) => {
                return Err(PyrucastError::Message(format!(
                    "FluidStructure: cell {k} of the wall lies inside the fluid, between two of \
                     its cells — the wall must bound the fluid"
                )))
            }
            None => {
                return Err(PyrucastError::Message(format!(
                    "FluidStructure: cell {k} of the wall is no face of the fluid — build the \
                     fluid on the nodes of the wall: a fluid on nodes of its own couples nothing"
                )))
            }
        }
    }
    Ok(reversed)
}

/// Errors unless every node of the wall carries `variable` (the first
/// displacement) in a sub-model of `structure`.
fn on_structure(wall: &Handle<SubMesh>, structure: &Model, variable: &str) -> Result<()> {
    let mut carried: HashSet<NodeId> = HashSet::new();
    for mesh in cells_carrying(structure, variable) {
        carried.extend(mesh.read().connectivity().iter().copied());
    }
    match wall
        .read()
        .connectivity()
        .iter()
        .find(|node| !carried.contains(node))
    {
        Some(node) => Err(PyrucastError::Message(format!(
            "FluidStructure: node {} of the wall carries no `{variable}` of the structure — the \
             wall must lie on the structure",
            node.0
        ))),
        None => Ok(()),
    }
}

impl SubModelKind for FluidStructure {
    fn primal_vars(&self) -> Vec<String> {
        self.components.iter().map(|c| c.variable.clone()).collect()
    }

    fn dual_vars(&self) -> Vec<String> {
        self.components.iter().map(|c| c.dual.clone()).collect()
    }

    fn as_domain(&self) -> Option<&dyn Domain> {
        Some(self)
    }

    fn mass_layout(&self) -> Option<MatrixLayout> {
        Some(self.layout())
    }

    /// The mass alone: the wall adds no stiffness, nor any other matrix.
    fn contributions(
        &self,
        kind: MatrixKind,
        _material: Option<&Handle<SubElementField>>,
    ) -> Result<Vec<Contribution>> {
        Ok(match kind {
            MatrixKind::Mass => vec![Contribution::Computed(self.layout())],
            _ => Vec::new(),
        })
    }

    /// Neither the structure's nor the fluid's: a term tying two physics
    /// belongs to neither, so that each can be taken out of the coupled model
    /// alone.
    fn physics(&self) -> &'static [Physics] {
        &[Physics::Other]
    }

    fn label(&self) -> &'static str {
        "FluidStructure"
    }

    fn render(&self, _opts: &DumpOptions) -> String {
        let primal = self.primal_vars().join(", ");
        let dual = self.dual_vars().join(", ");
        let n = self.support.read().cell_count();
        format!(
            "SubModel<FluidStructure>\n  primal var(s): {primal}\n  dual var(s):   {dual}\n  \
             support: {n} node(s)"
        )
    }
}

impl Domain for FluidStructure {
    fn material_fespace(&self) -> Handle<SubFiniteElementSpace> {
        self.fespace.clone()
    }

    fn material_components(&self) -> Vec<String> {
        vec![FLUID_DENSITY.to_string()]
    }

    /// `ρ_f ∫ N_i n_a N_j` between `u_a(i)` and `φ(j)`, both ways, node-major
    /// over `(u_x…u_d, φ)`; `n` out of the fluid. Fails only on a degenerate
    /// cell, whose normal does not exist.
    fn element_mass(
        &self,
        geoms: &[CellGeom],
        material: &SubElementField,
        lay: &ElementLayout,
        ke: &mut [f64],
    ) -> Result<()> {
        let geom = &geoms[0];
        let (n, d) = (geom.n_nodes, geom.space_dim);
        let k = d + 1;
        let side = k * n;
        let rho = lay.material[0] as usize;
        // Once per cell, before the Gauss loop.
        let sign = if self.reversed[geom.cell] { -1.0 } else { 1.0 };
        let mut n_buf = [0.0_f64; MAX_CELL_DOFS];
        let mut normal = [0.0_f64; 3];
        for g in 0..geom.n_gauss {
            let w = sign * geom.det_j_w(g) * material.row(geom.cell, g)[rho];
            geom.normal(g, &mut normal[..d])?;
            let shape = geom.field_n_at_g(g, &mut n_buf);
            for i in 0..n {
                for j in 0..n {
                    let nn = shape[i] * shape[j] * w;
                    for a in 0..d {
                        ke[(k * i + a) * side + k * j + d] += nn * normal[a];
                        ke[(k * j + d) * side + k * i + a] += nn * normal[a];
                    }
                }
            }
        }
        Ok(())
    }
}

crate::physics_operator! {
    /// Fluid–structure `Model` spanning **every** zone of the wall `fespace`:
    /// one [`SubModel::FluidStructure`] per zone, between `structure` and
    /// `fluid`. Material `rho_fluid`, supplied at assembly time.
    ///
    /// ```
    /// # use pyrucast::aggregate::Aggregate;
    /// # use pyrucast::atoms::{ElementType, Node};
    /// # use pyrucast::containers::finite_element_space::FiniteElementSpace;
    /// # use pyrucast::containers::mesh::{Mesh, SubMesh};
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # use pyrucast::models::shell::ShellFormulation;
    /// # use pyrucast::models::symmetry::MaterialSymmetry;
    /// # use pyrucast::models::Physics;
    /// # use pyrucast::ops::{mesh, model};
    /// # let coords = Handle::new(Coords::new(3).unwrap());
    /// # let n: Vec<Node> = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]
    /// #     .iter().map(|p| Node::create_in(coords.clone(), p).unwrap()).collect();
    /// # let mut sm = SubMesh::new(coords.clone(), ElementType::TRI3);
    /// # sm.add_cell(&n.iter().map(|x| x.id()).collect::<Vec<_>>())?;
    /// let plate = Mesh::from_submesh(sm);
    /// let air = mesh::extrude(&plate, &[0.0, 0.0, -1.0], 1, None)?;
    /// let table = model::shell(
    ///     &FiniteElementSpace::lagrange1(&plate)?, ShellFormulation::Kirchhoff,
    ///     MaterialSymmetry::Isotropic)?;
    /// let fluid = model::acoustic_fluid(&FiniteElementSpace::lagrange1(&air)?)?;
    /// let wall = model::fluid_structure(&FiniteElementSpace::lagrange1(&plate)?, &table, &fluid)?;
    /// // Neither mechanical nor acoustic: each physics comes out alone.
    /// assert_eq!(wall.filter(Physics::Other).len(), 1);
    /// assert!(wall.filter(Physics::Mechanical).is_empty());
    /// # Ok::<(), pyrucast::PyrucastError>(())
    /// ```
    pub fn fluid_structure(fespace, structure: Model, fluid: Model) via SubModel::fluid_structure;
    python: "The wet wall where an acoustic fluid meets a structure.\n\nOn the wetted surface Σ the fluid follows the wall (`∇phi·n = u·n`) and its\npressure loads it: one symmetric term of the mass, `ρ_f ∫_Σ N n N` between the\ndisplacements of `structure` and the potential `phi` of `fluid`, with `n` out\nof the fluid. No relation, no stiffness.\n\nΣ shares its nodes with both: build the fluid on the nodes of the wall. The\nnormal needs no care: each cell of Σ is found among the faces of the fluid,\nand turned out of it.\n\nMaterial: `rho_fluid`, the density of the fluid (not `rho`, which on a shell\nwould be the structure's).\n\n# Parameters\n\n- `fespace`: the FE space of the wall Σ, of boundary cells.\n- `structure`: the model whose displacements `u_x…` the wall carries — a\n  shell, a solid.\n- `fluid`: the model of the fluid (`pyrucast.model.acoustic_fluid`), whose\n  `phi` the wall carries and whose cells Σ bounds.\n\n# Returns\n\nA `Model` with one sub-model per zone of `fespace`.\n\n# Raises\n\n`RuntimeError` if the cells are not a boundary, if `structure` has no\ndisplacements or does not carry a node of Σ, if `fluid` has no `phi`, or if a\ncell of Σ is not a face of exactly one cell of the fluid."
}
