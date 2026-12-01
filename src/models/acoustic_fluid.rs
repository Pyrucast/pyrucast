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
//! The `φ` rows carry no stiffness: [`stiffness_layout`](SubModelKind::stiffness_layout)
//! declares `p` alone, and the eigenvalue solver drops the share of the mass
//! on the rows a stiffness leaves empty (see [`crate::ops::solver::eigen`]).
//!
//! Rigid walls are the natural condition (`∇φ·n = 0`); an opening to the
//! outside holds `p = 0` **and** `φ = 0`, two Dirichlet conditions.

use crate::containers::element_field::SubElementField;
use crate::containers::finite_element_space::SubFiniteElementSpace;
use crate::containers::matrix::{DofOrdering, Symmetry};
use crate::containers::mesh::SubMesh;
use crate::containers::model::SubModel;
use crate::dump::DumpOptions;
use crate::error::{PyrucastError, Result};
use crate::handle::Handle;
use crate::models::kernel::MAX_CELL_DOFS;
use crate::models::owned_components;
use crate::models::{CellGeom, Domain, ElementLayout, MatrixLayout, Physics, SubModelKind};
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
/// # use pyrucast::models::{Domain, SubModelKind};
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
    /// The POI1 companion of the subspace's zone: rows and columns of every
    /// block.
    pub(crate) support: Handle<SubMesh>,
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
        let (submesh, space_dim, ref_dim) = {
            let s = fespace.read();
            (s.submesh(), s.space_dim(), s.ref_dim())
        };
        if ref_dim != space_dim {
            return Err(PyrucastError::Message(format!(
                "AcousticFluid: a fluid fills the space — expected {space_dim}-D cells in a \
                 {space_dim}-D configuration, got {ref_dim}-D cells"
            )));
        }
        let support = SubMesh::to_poi1(&submesh);
        Ok(Self { fespace, support })
    }

    /// The layout on the first `unknowns` of `p, phi` and their duals: the
    /// stiffness reads `p` alone, the mass both.
    fn layout(&self, unknowns: usize) -> MatrixLayout {
        MatrixLayout {
            fespaces: vec![self.fespace.clone()],
            support: self.support.clone(),
            dual_vars: owned_components(&DUAL[..unknowns]),
            primal_vars: owned_components(&PRIMAL[..unknowns]),
            ordering: DofOrdering::NodesThenVars,
            symmetry: Symmetry::Full,
        }
    }
}

impl SubModelKind for AcousticFluid {
    fn primal_vars(&self) -> Vec<String> {
        owned_components(&PRIMAL)
    }

    fn dual_vars(&self) -> Vec<String> {
        owned_components(&DUAL)
    }

    fn as_domain(&self) -> Option<&dyn Domain> {
        Some(self)
    }

    /// `p` alone: the potential has no stiffness, and the layout says so
    /// rather than assembling a block of zeros — which is what lets the
    /// eigenvalue solver find its rows empty.
    fn stiffness_layout(&self) -> Option<MatrixLayout> {
        Some(self.layout(1))
    }

    /// Both unknowns: `Q₀/c²` between `p` and `φ`, `−ρH` on `φ`.
    fn mass_layout(&self) -> Option<MatrixLayout> {
        Some(self.layout(2))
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
        for g in 0..geom.n_gauss {
            let shape = geom.n_at_g(g);
            let row = material.row(geom.cell, g);
            let (rho, c) = (row[mat[RHO] as usize], row[mat[SOUND_SPEED] as usize]);
            let w = primal.row(geom.cell, g)[lay[0] as usize] * geom.det_j_w(g) / (rho * c * c);
            for i in 0..geom.n_nodes {
                fe[i] += w * shape[i];
            }
        }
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
        let n = self.support.read().cell_count();
        format!(
            "SubModel<AcousticFluid>\n  primal var(s): {primal}\n  dual var(s):   {dual}\n  \
             support: {n} node(s)"
        )
    }
}

impl Domain for AcousticFluid {
    fn material_fespace(&self) -> Handle<SubFiniteElementSpace> {
        self.fespace.clone()
    }

    fn material_components(&self) -> Vec<String> {
        owned_components(&MATERIAL_COMPONENTS)
    }

    /// `K_ij = Σ_g N_i N_j |J|_g w_g/(ρc²)` on `p` alone.
    fn element_matrix(
        &self,
        geoms: &[CellGeom],
        material: &SubElementField,
        lay: &ElementLayout,
        ke: &mut [f64],
    ) -> Result<()> {
        let geom = &geoms[0];
        let n = geom.n_nodes;
        let (rho, c) = (
            lay.material[RHO] as usize,
            lay.material[SOUND_SPEED] as usize,
        );
        for g in 0..geom.n_gauss {
            let shape = geom.n_at_g(g);
            let row = material.row(geom.cell, g);
            let w = geom.det_j_w(g) / (row[rho] * row[c] * row[c]);
            for i in 0..n {
                for j in 0..n {
                    ke[i * n + j] += shape[i] * shape[j] * w;
                }
            }
        }
        Ok(())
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
        let (n, d) = (geom.n_nodes, geom.space_dim);
        let side = 2 * n;
        let (rho, c) = (
            lay.material[RHO] as usize,
            lay.material[SOUND_SPEED] as usize,
        );
        let mut dn_buf = [0.0_f64; MAX_CELL_DOFS];
        for g in 0..geom.n_gauss {
            let dn = &mut dn_buf[..n * d];
            geom.dn_dx(g, dn)?;
            let shape = geom.n_at_g(g);
            let row = material.row(geom.cell, g);
            let w = geom.det_j_w(g);
            let (q, h) = (w / (row[c] * row[c]), -w * row[rho]);
            for i in 0..n {
                for j in 0..n {
                    let nn = shape[i] * shape[j] * q;
                    let grad: f64 = (0..d).map(|a| dn[i * d + a] * dn[j * d + a]).sum();
                    // p row, φ column; φ row, p column; φ row, φ column.
                    ke[2 * i * side + 2 * j + 1] += nn;
                    ke[(2 * i + 1) * side + 2 * j] += nn;
                    ke[(2 * i + 1) * side + 2 * j + 1] += h * grad;
                }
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
