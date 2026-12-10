//! Acoustic fluid — a fluid at rest, in pressure and displacement potential.
//!
//! A compressible, inviscid fluid at rest (the air of a cavity) moves without
//! rotating: its displacement derives from a potential, `u_F = ∇φ`. Euler's
//! equation, `ρ ü_F = −∇p`, then gives `p = ρω²φ` at the angular frequency
//! `ω`, and the compressibility `p = −ρc² div u_F` gives
//! `−Δφ = p/(ρc²)`. The fluid carries **both** unknowns, at every node, and
//! states the two relations weakly, for test functions `q`:
//!
//! ```text
//! p row:   ∫ p q/(ρc²) = ω² ∫ φ q/c²                     (Euler)
//! φ row:   0 = ω² ( ∫ p q/c² − ρ ∫ ∇φ·∇q + ρ ∫_Σ u·n q )  (compressibility, wall)
//! ```
//!
//! With `Q₀ = ∫ N Nᵀ` and `H = ∫ ∇N·∇Nᵀ`, the fluid's matrices are
//!
//! ```text
//! K = [ Q₀/(ρc²)  0 ]        M = [ 0       Q₀/c² ]
//!     [ 0         0 ]            [ Q₀/c²   −ρH   ]
//! ```
//!
//! on `(p, φ)`. Both are symmetric, and so is the coupling to a structure,
//! `ρ ∫_Σ N n N` between `u` and `φ` in the mass
//! ([`fluid_structure`](crate::models::fluid_structure)): this is why the
//! potential is carried beside the pressure, where the pressure alone would
//! couple through a stiffness on one side and a mass on the other. In the
//! fluid alone the two eliminate to `H φ = (ω²/c²) Q₀ φ`, the Helmholtz
//! equation; on the same nodes, `P = ρω²Φ` holds node by node.
//!
//! The `φ` rows carry no stiffness: the stiffness [`layout`](SubModelKind::layout)
//! declares `p` alone, and the eigenvalue solver drops the share of the mass
//! on the rows a stiffness leaves empty (see [`crate::ops::solver::eigen`]).
//!
//! Rigid walls are the natural condition (`∇φ·n = 0`); an opening to the
//! outside holds `p = 0` **and** `φ = 0`, two Dirichlet conditions.

use crate::containers::element_field::SubElementField;
use crate::containers::finite_element_space::SubFiniteElementSpace;
use crate::containers::model::SubModel;
use crate::dump::DumpOptions;
use crate::error::{PyrucastError, Result};
use crate::handle::Handle;
use crate::models::kernel::{
    gradient_matrix, value_matrix, value_vector, GradientCoefficient, MAX_CELL_NODES,
};
use crate::models::owned_components;
use crate::models::{no_kernel, KernelState, MatrixKind};
use crate::models::{CellGeom, ElementLayout, MatrixLayout, Physics, SubModelKind};
use serde::{Deserialize, Serialize};

/// The pressure, first unknown of an acoustic fluid.
///
/// ```
/// # use pyrucast::models::acoustic_fluid;
/// assert_eq!(acoustic_fluid::PRESSURE, "p");
/// ```
pub const PRESSURE: &str = "p";
/// The displacement potential, second unknown: `u_F = ∇φ`.
///
/// ```
/// # use pyrucast::models::acoustic_fluid;
/// assert_eq!(acoustic_fluid::POTENTIAL, "phi");
/// ```
pub const POTENTIAL: &str = "phi";
/// Primal unknowns, in the order of every block.
const PRIMAL: [&str; 2] = [PRESSURE, POTENTIAL];
/// Dual rows, paired with [`PRIMAL`] by position.
const DUAL: [&str; 2] = ["f_p", "f_phi"];
/// Required material: the density and the speed of sound.
const MATERIAL_COMPONENTS: [&str; 2] = ["rho", "c"];
/// Positions in [`MATERIAL_COMPONENTS`].
const RHO: usize = 0;
const SOUND_SPEED: usize = 1;

/// An acoustic fluid on a **volume** FE subspace (a surface in 2-D): unknowns
/// `p` and `phi` at every node, material `rho` and `c`.
///
/// ```
/// # use pyrucast::aggregate::Aggregate;
/// # use pyrucast::atoms::{ElementType, Node};
/// # use pyrucast::containers::finite_element_space::FiniteElementSpace;
/// # use pyrucast::containers::mesh::{Mesh, SubMesh};
/// # use pyrucast::coords::Coords;
/// # use pyrucast::handle::Handle;
/// # use pyrucast::models::SubModelKind;
/// # use pyrucast::models::acoustic_fluid::AcousticFluid;
/// # let coords = Handle::new(Coords::new(3).unwrap());
/// # let n: Vec<Node> = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
/// #     .iter().map(|p| Node::create_in(coords.clone(), p).unwrap()).collect();
/// # let mut sm = SubMesh::new(coords.clone(), ElementType::TET4);
/// # sm.add_cell(&n.iter().map(|x| x.id()).collect::<Vec<_>>())?;
/// # let fes = FiniteElementSpace::lagrange1(&Mesh::from_submesh(sm))?;
/// let air = AcousticFluid::new(fes.get(0)?)?;
/// assert_eq!(air.primal_vars(), ["p", "phi"]);
/// assert_eq!(air.material_components(), ["rho", "c"]);
/// # Ok::<(), pyrucast::PyrucastError>(())
/// ```
#[derive(Clone, Serialize, Deserialize)]
pub struct AcousticFluid {
    pub(crate) fespace: Handle<SubFiniteElementSpace>,
}

impl AcousticFluid {
    /// An acoustic fluid on `fespace`. Errors unless its cells fill the space
    /// (a volume in 3-D, a surface in 2-D): a fluid has no thickness to
    /// integrate a surface or a line over.
    ///
    /// ```
    /// # use pyrucast::aggregate::Aggregate;
    /// # use pyrucast::atoms::{ElementType, Node};
    /// # use pyrucast::containers::finite_element_space::FiniteElementSpace;
    /// # use pyrucast::containers::mesh::{Mesh, SubMesh};
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # use pyrucast::models::acoustic_fluid::AcousticFluid;
    /// # let coords = Handle::new(Coords::new(3).unwrap());
    /// # let n: Vec<Node> = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]
    /// #     .iter().map(|p| Node::create_in(coords.clone(), p).unwrap()).collect();
    /// # let mut sm = SubMesh::new(coords.clone(), ElementType::TRI3);
    /// # sm.add_cell(&n.iter().map(|x| x.id()).collect::<Vec<_>>())?;
    /// # let fes = FiniteElementSpace::lagrange1(&Mesh::from_submesh(sm))?;
    /// // A triangle in 3-D is a surface: no fluid lives on it.
    /// assert!(AcousticFluid::new(fes.get(0)?).is_err());
    /// # Ok::<(), pyrucast::PyrucastError>(())
    /// ```
    pub fn new(fespace: Handle<SubFiniteElementSpace>) -> Result<Self> {
        let (space_dim, ref_dim) = {
            let s = fespace.read();
            (s.space_dim(), s.ref_dim())
        };
        if ref_dim != space_dim {
            return Err(PyrucastError::Message(format!(
                "AcousticFluid: a fluid fills the space — expected {space_dim}-D cells in a \
                 {space_dim}-D configuration, got {ref_dim}-D cells"
            )));
        }
        Ok(Self { fespace })
    }
}

impl SubModelKind for AcousticFluid {
    fn primal_vars(&self) -> Vec<String> {
        owned_components(&PRIMAL)
    }

    fn dual_vars(&self) -> Vec<String> {
        owned_components(&DUAL)
    }

    /// The pressure itself, read at the Gauss points: the fluid has no law
    /// whose output its internal force would integrate.
    fn internal_force_reads(&self) -> Vec<String> {
        vec![PRESSURE.to_string()]
    }

    /// `f_p,i = ∫ p N_i/(ρc²)` — equal to `(K·x)_i`, as it must be.
    fn internal_force_element(
        &self,
        geoms: &[CellGeom],
        primal: &SubElementField,
        lay: &[u32],
        material: &SubElementField,
        mat: &[u32],
        fe: &mut [f64],
    ) -> Result<()> {
        let geom = &geoms[0];
        value_vector(
            geom,
            |g, _| {
                let row = material.row(geom.cell, g);
                let (rho, c) = (row[mat[RHO] as usize], row[mat[SOUND_SPEED] as usize]);
                primal.row(geom.cell, g)[lay[0] as usize] / (rho * c * c)
            },
            fe,
        );
        Ok(())
    }

    /// A linear fluid: the consistent tangent **is** the stiffness.
    fn tangent_is_stiffness(&self) -> bool {
        true
    }

    fn physics(&self) -> &'static [Physics] {
        &[Physics::Acoustic]
    }

    fn label(&self) -> &'static str {
        "AcousticFluid"
    }

    fn render(&self, _opts: &DumpOptions) -> String {
        let primal = self.primal_vars().join(", ");
        let dual = self.dual_vars().join(", ");
        let n = self.fespace.read().submesh().read().node_index().len();
        format!(
            "SubModel<AcousticFluid>\n  primal var(s): {primal}\n  dual var(s):   {dual}\n  \
             support: {n} node(s)"
        )
    }

    fn fespace(&self) -> Option<&Handle<SubFiniteElementSpace>> {
        Some(&self.fespace)
    }

    fn material_components(&self) -> Vec<String> {
        owned_components(&MATERIAL_COMPONENTS)
    }

    fn matrices(&self) -> &'static [MatrixKind] {
        &[MatrixKind::Stiffness, MatrixKind::Mass]
    }

    /// The stiffness couples `p` alone; the mass couples `p` and `phi`.
    fn layout(&self, kind: MatrixKind, galerkin: MatrixLayout) -> MatrixLayout {
        match kind {
            MatrixKind::Stiffness => MatrixLayout {
                dual_vars: owned_components(&DUAL[..1]),
                primal_vars: owned_components(&PRIMAL[..1]),
                ..galerkin
            },
            _ => galerkin,
        }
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
            (MatrixKind::Stiffness, _) => {
                self.element_stiffness(geoms, material, lay, ke);
                Ok(())
            }
            (MatrixKind::Mass, _) => self.element_mass(geoms, material, lay, ke),
            (kind, _) => Err(no_kernel(self.label(), kind)),
        }
    }
}

/// The cell kernels [`SubModelKind::element_matrix`] dispatches to, one
/// per matrix kind.
impl AcousticFluid {
    /// `K_ij = Σ_g N_i N_j |J|_g w_g/(ρc²)` on `p` alone.
    fn element_stiffness(
        &self,
        geoms: &[CellGeom],
        material: &SubElementField,
        lay: &ElementLayout,
        ke: &mut [f64],
    ) {
        let geom = &geoms[0];
        let (rho, c) = (
            lay.material[RHO] as usize,
            lay.material[SOUND_SPEED] as usize,
        );
        value_matrix(
            geom,
            |g| {
                let row = material.row(geom.cell, g);
                1.0 / (row[rho] * row[c] * row[c])
            },
            ke,
        );
    }

    /// `M = [[0, Q₀/c²], [Q₀/c², −ρH]]` on `(p, φ)`, node-major
    /// (`ke[(2i+v)·2n + 2j+w]`). Fails only on a degenerate cell, whose shape
    /// gradients do not exist.
    fn element_mass(
        &self,
        geoms: &[CellGeom],
        material: &SubElementField,
        lay: &ElementLayout,
        ke: &mut [f64],
    ) -> Result<()> {
        let geom = &geoms[0];
        let n = geom.n_nodes;
        let side = 2 * n;
        let (rho, c) = (
            lay.material[RHO] as usize,
            lay.material[SOUND_SPEED] as usize,
        );
        // The three sub-blocks are scalar cell matrices, integrated apart and
        // then placed in `ke`, where `p` and `φ` interleave node by node.
        let mut block = [0.0_f64; MAX_CELL_NODES * MAX_CELL_NODES];
        let block = &mut block[..n * n];
        // `∫ Nᵢ Nⱼ / c²`: `p` row and `φ` column, and `φ` row and `p` column.
        value_matrix(
            geom,
            |g| {
                let row = material.row(geom.cell, g);
                1.0 / (row[c] * row[c])
            },
            block,
        );
        for i in 0..n {
            for j in 0..n {
                ke[2 * i * side + 2 * j + 1] += block[i * n + j];
                ke[(2 * i + 1) * side + 2 * j] += block[i * n + j];
            }
        }
        // `−ρ ∫ ∇Nᵢ · ∇Nⱼ`: `φ` row and `φ` column.
        block.fill(0.0);
        gradient_matrix(
            geom,
            |g| {
                Ok(GradientCoefficient::Scalar(
                    -material.row(geom.cell, g)[rho],
                ))
            },
            block,
        )?;
        for i in 0..n {
            for j in 0..n {
                ke[(2 * i + 1) * side + 2 * j + 1] += block[i * n + j];
            }
        }
        Ok(())
    }
}

crate::physics_operator! {
    /// Acoustic-fluid `Model` spanning **every** subspace of `fespace` — one
    /// [`SubModel::AcousticFluid`] per [`SubFiniteElementSpace`]. Material
    /// `rho` and `c` are supplied at assembly time.
    ///
    /// ```
    /// # use pyrucast::aggregate::Aggregate;
    /// # use pyrucast::atoms::{ElementType, Node};
    /// # use pyrucast::containers::finite_element_space::FiniteElementSpace;
    /// # use pyrucast::containers::mesh::{Mesh, SubMesh};
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # use pyrucast::models::Physics;
    /// # use pyrucast::ops::model;
    /// # let coords = Handle::new(Coords::new(3).unwrap());
    /// # let n: Vec<Node> = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    /// #     .iter().map(|p| Node::create_in(coords.clone(), p).unwrap()).collect();
    /// # let mut sm = SubMesh::new(coords.clone(), ElementType::TET4);
    /// # sm.add_cell(&n.iter().map(|x| x.id()).collect::<Vec<_>>())?;
    /// # let fes = FiniteElementSpace::lagrange1(&Mesh::from_submesh(sm))?;
    /// let air = model::acoustic_fluid(&fes)?;
    /// assert_eq!(air.primal_vars(), ["p", "phi"]);
    /// // Its own nature: `filter` takes the cavity out of a coupled model.
    /// assert_eq!(air.filter(Physics::Acoustic).len(), 1);
    /// # Ok::<(), pyrucast::PyrucastError>(())
    /// ```
    pub fn acoustic_fluid(fespace) via SubModel::acoustic_fluid;
    python: "An acoustic fluid at rest: the air of a cavity, in pressure and potential.\n\nTwo unknowns per node: the pressure `p` and the displacement potential\n`phi`, with `u = grad phi` the displacement of the fluid and `p = rho ω² phi`.\nThe stiffness holds `∫ p q/(ρc²)` on `p` alone; the mass holds `∫ p q/c²`\nbetween `p` and `phi` and `−ρ ∫ ∇phi·∇q` on `phi`, so that the coupling to\na structure (`pyrucast.model.fluid_structure`) is symmetric too. Rigid walls\nare the natural condition; an opening holds `p = 0` and `phi = 0`, two\n`pyrucast.model.dirichlet`. The rows of `phi` carry no stiffness:\n`pyrucast.solver.eigen` drops their share of the mass, which would give one\nspurious zero mode per node.\n\nMaterial: `rho` (density) and `c` (speed of sound).\n\n# Parameters\n\n- `fespace`: the FE space of the fluid, of volume cells (surface cells in 2-D).\n\n# Returns\n\nA `Model` with one sub-model per subspace of `fespace`.\n\n# Raises\n\n`RuntimeError` if the cells do not fill the space."
}
