//! Exchange law across an **interface** between two meshes.
//!
//! Two bodies meeting along a surface do not, in general, share their nodes: an
//! imperfect contact, a coating, a joint, a membrane all let the field **jump**
//! across the interface while a flux crosses it in proportion to that jump:
//!
//! ```text
//! j·n = h · (c₁ − c₂)
//! ```
//!
//! `h` is the transfer coefficient (its inverse is the contact resistance). What
//! is transferred is the **caller's** to say: the sub-model is given the
//! exchanged variables — the same shape [`embedded`](crate::models::embedded)
//! and [`contact`](crate::models::contact) take — and derives its coefficients
//! `h_<primal>` and its fluxes `flux_<primal>` from them. The same law describes
//! a thermal contact resistance (`["T"]`), a coating on a diffusion
//! (`["c_H2"]`) and a bonded joint of finite stiffness (the displacements): the
//! mathematics is identical, only the names change.
//!
//! The variables must be unknowns of the model the interface couples into — its
//! `target`, typically the union of the two bodies — and that model gives both
//! the dual row each one couples into and the nature: `"T"` does not say it is
//! thermal, the conduction declaring it does. A variable declared by no one is
//! refused at construction rather than coupled to nothing.
//!
//! ## When *not* to use it on displacements
//!
//! Tying two surfaces by making `h` large is a **penalty** method, and a
//! [`Mpc`](crate::models::mpc) does it exactly, without degrading the
//! conditioning. The test is where the number comes from: if `h` comes from a
//! measurement this is physics; if `h` was chosen "large enough", it wanted a
//! constraint. See [`transfer`](crate::models::transfer), the module the two
//! exchange laws share.
//!
//! ## Four blocks, two of them off-diagonal
//!
//! The weak form of the exchange term over the interface `Γ` is
//!
//! ```text
//! ∮_Γ h (c₁ − c₂)(δc₁ − δc₂) dΓ
//! ```
//!
//! which expands into a **2×2 block structure** on the two sides' DOFs:
//!
//! ```text
//! ⎡ +K  −K ⎤          with   K_ij = h ∫_Γ N_i N_j dΓ
//! ⎣ −K  +K ⎦
//! ```
//!
//! The two diagonal blocks are ordinary [`Contribution::Computed`] blocks — rows
//! and columns on one mesh. The two off-diagonal ones have their rows on one mesh
//! and their columns on the other, which is exactly
//! [`Contribution::Coupling`]. This physics is its first user.
//!
//! The **sign** rides on the kernel, not on a factor threaded through the
//! assembler: [`SubModelKind::element_stiffness`] gives `+h∫N_iN_j` and
//! [`SubModelKind::coupling_element`] gives `−h∫N_iN_j`. Because each block picks
//! its kernel from its own contribution variant, the assembler needs to know
//! nothing about interfaces.
//!
//! ## Conforming sides
//!
//! The two sides must be **conforming**: same element type, same cell count,
//! cell `i` facing cell `i`, and node `k` of a cell facing node `k` of its
//! counterpart. That is checked geometrically at construction — the paired nodes
//! must be co-located — and reported rather than approximated. A non-matching
//! interface is a meshing problem; papering over it with a projection would be a
//! silent source of wrong fluxes.

use crate::aggregate::Aggregate;
use crate::atoms::NodeId;
use crate::containers::element_field::SubElementField;
use crate::containers::field::{SubField, ABSENT_ROW};
use crate::containers::finite_element_space::SubFiniteElementSpace;
use crate::containers::matrix::DofOrdering;
use crate::containers::matrix::{hash_name, hash_nodes, mint_pair, Symmetry, FNV_SEED};
use crate::containers::mesh::SubMesh;
use crate::containers::model::{Model, SubModel};
use crate::coords::Coords;
use crate::error::{PyrucastError, Result};
use crate::handle::Handle;
use crate::models::kernel::{require_nodal_basis, value_vector};
use crate::models::transfer::{
    coefficient_name, exchange_matrix, jump_name, physics_slice, target_pairs,
};
use crate::models::ElementLayout;
use crate::models::{
    Contribution, CouplingLayout, KernelCell, MatrixKind, MatrixLayout, Physics, SubModelKind,
};
use serde::{Deserialize, Serialize};

/// The geometric tolerance within which the two sides' paired nodes must be
/// co-located — what the Python face passes when `tol` is not given. In the
/// length unit of the mesh.
///
/// ```
/// # use pyrucast::models::interface_transfer;
/// // A conforming interface has its nodes coincident: the tolerance catches
/// // rounding only, not a mesh offset.
/// assert_eq!(interface_transfer::DEFAULT_TOL, 1e-9);
/// ```
pub const DEFAULT_TOL: f64 = 1e-9;

/// Exchange law between two conforming boundary FE subspaces.
///
/// ```
/// # use pyrucast::models::symmetry::MaterialSymmetry;
/// # use pyrucast::aggregate::Aggregate;
/// # use pyrucast::atoms::{ElementType, Node};
/// # use pyrucast::containers::finite_element_space::FiniteElementSpace;
/// # use pyrucast::containers::mesh::{Mesh, SubMesh};
/// # use pyrucast::coords::Coords;
/// # use pyrucast::handle::Handle;
/// # use pyrucast::models::interface_transfer::{InterfaceTransfer, DEFAULT_TOL};
/// # use pyrucast::models::SubModelKind;
/// # use pyrucast::ops::model;
/// # let coords = Handle::new(Coords::new(2).unwrap());
/// # let n: Vec<Node> = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]
/// #     .iter().map(|p| Node::create_in(coords.clone(), p).unwrap()).collect();
/// # let mut sm = SubMesh::new(coords.clone(), ElementType::TRI3);
/// # sm.add_cell(&[n[0].id(), n[1].id(), n[2].id()]).unwrap();
/// # let fes = FiniteElementSpace::lagrange1(&Mesh::from_submesh(sm)).unwrap();
/// # let zone = fes.get(0).unwrap();
/// // Two **conforming** borders — here the same one, which is enough to show
/// // the contract; in practice two facing sides.
/// let conduction = model::heat_conduction(&fes, MaterialSymmetry::Isotropic)?;
/// let i = InterfaceTransfer::new(zone.clone(), zone, &conduction, vec!["T".into()], DEFAULT_TOL)?;
/// assert_eq!(i.primal_vars(), vec!["T".to_string()]);
/// # Ok::<(), pyrucast::PyrucastError>(())
/// ```
#[derive(Clone, Serialize, Deserialize)]
pub struct InterfaceTransfer {
    pub(crate) side_a: Handle<SubFiniteElementSpace>,
    pub(crate) side_b: Handle<SubFiniteElementSpace>,
    /// The transferred quantities, as `(primal, dual)` pairs — the duals read
    /// from the target at construction.
    pub(crate) components: Vec<(String, String)>,
    /// The physics nature this exchange belongs to — what `model.filter(…)`
    /// selects it by. Free variable names cannot imply it, so it is read from
    /// the target at construction and kept.
    pub(crate) physics: Physics,
}

impl InterfaceTransfer {
    /// Exchange law across the interface between two **conforming** boundary FE
    /// subspaces, coupling into `target`.
    ///
    /// `target` is the model whose unknowns the interface ties — usually the
    /// union of the two bodies. Every variable must be one of its unknowns, the
    /// row it couples into is the dual `target` pairs it with, and all must
    /// belong to one nature, which the interface then carries. `tol` is a
    /// **distance**, in the length unit of the mesh; the Python face defaults
    /// it to [`DEFAULT_TOL`] (`1e-9`). Errors on an empty `variables`, on a
    /// variable `target` does not declare, on variables of two natures, and
    /// unless the two sides match cell for cell and node for node, within
    /// `tol` of each other.
    ///
    /// ```
    /// # use pyrucast::models::symmetry::MaterialSymmetry;
    /// # use pyrucast::aggregate::Aggregate;
    /// # use pyrucast::atoms::{ElementType, Node};
    /// # use pyrucast::containers::finite_element_space::FiniteElementSpace;
    /// # use pyrucast::containers::mesh::{Mesh, SubMesh};
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # use pyrucast::models::interface_transfer::{InterfaceTransfer, DEFAULT_TOL};
    /// # use pyrucast::models::{Physics, SubModelKind};
    /// # use pyrucast::ops::model;
    /// # let coords = Handle::new(Coords::new(2).unwrap());
    /// # let n: Vec<Node> = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]
    /// #     .iter().map(|p| Node::create_in(coords.clone(), p).unwrap()).collect();
    /// # let mut sm = SubMesh::new(coords.clone(), ElementType::TRI3);
    /// # sm.add_cell(&[n[0].id(), n[1].id(), n[2].id()]).unwrap();
    /// # let fes = FiniteElementSpace::lagrange1(&Mesh::from_submesh(sm)).unwrap();
    /// # let zone = fes.get(0).unwrap();
    /// let diffusion = model::fick(&fes, "H2", MaterialSymmetry::Isotropic)?;
    /// // A coating on diffusion: the kind comes from the Fick model.
    /// let i = InterfaceTransfer::new(
    ///     zone.clone(), zone.clone(), &diffusion, vec!["c_H2".into()], DEFAULT_TOL)?;
    /// assert_eq!(i.physics(), &[Physics::Diffusion]);
    /// assert_eq!(i.dual_vars(), vec!["j_H2".to_string()]);
    /// // The target does not declare temperature: refused rather than coupled to nothing.
    /// assert!(InterfaceTransfer::new(zone.clone(), zone, &diffusion, vec!["T".into()], DEFAULT_TOL)
    ///     .is_err());
    /// # Ok::<(), pyrucast::PyrucastError>(())
    /// ```
    pub fn new(
        side_a: Handle<SubFiniteElementSpace>,
        side_b: Handle<SubFiniteElementSpace>,
        target: &Model,
        variables: Vec<String>,
        tol: f64,
    ) -> Result<Self> {
        require_nodal_basis(&side_a, "InterfaceTransfer")?;
        require_nodal_basis(&side_b, "InterfaceTransfer")?;
        let (components, physics) = target_pairs("InterfaceTransfer", target, &variables)?;
        let (mesh_a, mesh_b) = (side_a.read().submesh(), side_b.read().submesh());
        check_conforming_geometry(&mesh_a, &mesh_b, tol)?;
        Ok(Self {
            side_a,
            side_b,
            components,
            physics,
        })
    }

    /// The layout of a diagonal block, on one side of the interface.
    fn diagonal_layout(&self, subfespace: &Handle<SubFiniteElementSpace>) -> MatrixLayout {
        MatrixLayout {
            fespaces: vec![subfespace.clone()],
            dual_vars: self.dual_vars(),
            primal_vars: self.primal_vars(),
            ordering: DofOrdering::NodesThenVars,
            symmetry: Symmetry::Full,
        }
    }

    /// One interpolation of the primal at one side's points.
    fn interp_side(
        subfespace: &Handle<SubFiniteElementSpace>,
        solution: &crate::containers::node_field::NodeField,
    ) -> Result<Handle<SubElementField>> {
        let mut one = crate::containers::finite_element_space::FiniteElementSpace::empty();
        one.add_sub(subfespace.clone())?;
        crate::ops::element_field::interp_to_gauss(solution, &one)?.get(0)
    }
}

impl SubModelKind for InterfaceTransfer {
    fn primal_vars(&self) -> Vec<String> {
        self.components.iter().map(|(p, _)| p.clone()).collect()
    }

    fn dual_vars(&self) -> Vec<String> {
        self.components.iter().map(|(_, d)| d.clone()).collect()
    }

    /// A linear exchange: the consistent tangent **is** its stiffness.
    fn tangent_is_stiffness(&self) -> bool {
        true
    }

    fn physics(&self) -> &'static [Physics] {
        physics_slice(self.physics)
    }

    /// The four blocks of the exchange law — two diagonal, two coupling. Nothing
    /// but the stiffness: an interface law adds no mass, no geometric stiffness.
    fn contributions(&self, kind: MatrixKind) -> Result<Vec<Contribution>> {
        if kind != MatrixKind::Stiffness {
            return Ok(Vec::new());
        }
        // The two diagonal blocks integrate `∫ NᵢNⱼ` on one support, so each is
        // symmetric on its own. The two off-diagonal ones are each other's
        // transpose, hence one pair: the measure is taken from the row side and
        // the two sides carry the same surface, which `new` checks.
        let mut h = FNV_SEED;
        for side in [&self.side_a, &self.side_b] {
            h = hash_nodes(h, side.read().submesh().read().connectivity());
        }
        for name in self.dual_vars().iter().chain(&self.primal_vars()) {
            h = hash_name(h, name);
        }
        let (id_ab, id_ba) = mint_pair(h);
        // Rows on one side, columns on the other.
        let coupling =
            |rows: &Handle<SubFiniteElementSpace>, cols: &Handle<SubFiniteElementSpace>, id| {
                Contribution::Coupling(CouplingLayout {
                    fespaces: vec![rows.clone()],
                    col_fespaces: vec![cols.clone()],
                    dual_vars: self.dual_vars(),
                    primal_vars: self.primal_vars(),
                    ordering: DofOrdering::NodesThenVars,
                    symmetry: Symmetry::Half(id),
                })
            };
        Ok(vec![
            Contribution::Computed(self.diagonal_layout(&self.side_a)),
            Contribution::Computed(self.diagonal_layout(&self.side_b)),
            coupling(&self.side_a, &self.side_b, id_ab),
            coupling(&self.side_b, &self.side_a, id_ba),
        ])
    }

    /// Internal fluxes `q_i = ∫ N_i · flux dΓ` — weighted by `N`, not by `Bᵀ`,
    /// exactly as for convection: the interface integrand is a flux **density**,
    /// not a gradient-conjugate quantity.
    ///
    /// Two terms, one per side: `∫ h·(a₁−a₂)·N` on A and its opposite on B.
    ///
    /// The integral of a difference is the difference of the integrals, and each
    /// scatters onto **one** space, its own. What is coupled is the matrix — rows
    /// on A, columns on B — not the vector: a residual produces only one number
    /// per node.
    fn internal_force_contribution(&self) -> Vec<crate::models::ResidualContribution> {
        [&self.side_a, &self.side_b]
            .into_iter()
            .map(|side| crate::models::ResidualContribution::Computed(self.diagonal_layout(side)))
            .collect()
    }

    /// The jump `a₁ − a₂` at the points, seen from the `subfespace` side: positive on
    /// A, negative on B. Both sides being **conforming** — same element type, same
    /// cell count, cell `i` of one facing cell `i` of the other — the two
    /// interpolations align index for index and the jump is a subtraction, not a
    /// projection.
    fn residual_input(
        &self,
        subfespace: &Handle<SubFiniteElementSpace>,
        solution: &crate::containers::node_field::NodeField,
    ) -> Result<Handle<SubElementField>> {
        let on_a = Handle::same_object(subfespace, &self.side_a);
        let a = Self::interp_side(&self.side_a, solution)?;
        let b = Self::interp_side(&self.side_b, solution)?;
        let (plus, minus) = if on_a { (&a, &b) } else { (&b, &a) };
        let names: Vec<String> = self.components.iter().map(|(p, _)| jump_name(p)).collect();
        let nj = names.len();
        let mut out = SubElementField::new(subfespace.clone(), names)?;
        {
            let (p, m) = (plus.read(), minus.read());
            // Both interpolated fields carry **every** component of the solution, in its
            // order; the jump carries only one per primal. Indices are therefore
            // resolved by name, once for the zone, never by position — as soon as the
            // solution carries a multiplier or a second physics, the two layouts
            // diverge.
            let primals: Vec<&str> = self.components.iter().map(|(v, _)| v.as_str()).collect();
            let ip = p.resolve_components(&primals, "solution")?;
            let im = m.resolve_components(&primals, "solution")?;
            let np = p.component_count();
            let nm = m.component_count();
            // Both sides are conforming by construction; we prove it once here rather
            // than let the indexing find out.
            let rows = p.cell_count() * p.gauss_count();
            if m.cell_count() * m.gauss_count() != rows {
                return Err(PyrucastError::Message(format!(
                    "InterfaceTransfer: the two sides carry {rows} and {} integration \
                     point(s) — a jump needs them point for point",
                    m.cell_count() * m.gauss_count()
                )));
            }
            let (vp, vm) = (p.values(), m.values());
            let dst = out.values_mut();
            for row in 0..rows {
                for v in 0..nj {
                    dst[row * nj + v] = vp[row * np + ip[v]] - vm[row * nm + im[v]];
                }
            }
        }
        Ok(Handle::new(out))
    }

    /// The **jump**, not a flux: what the term reads at the point is `a₁ − a₂`,
    /// and that is what it multiplies by the coefficient.
    fn internal_force_reads(&self) -> Vec<String> {
        self.components.iter().map(|(p, _)| jump_name(p)).collect()
    }

    /// `q_i = ∫ h·(a₁−a₂)·N_i dΓ` on the side considered — the coefficient that
    /// built `∫h NᵀN`, applied to the jump, without going through a law.
    fn internal_force_element(
        &self,
        cells: &[KernelCell],
        jump: &SubElementField,
        lay: &[usize],
        material: &SubElementField,
        mat: &[usize],
        fe: &mut [f64],
    ) -> Result<()> {
        let cell = &cells[0];
        let geom = &cell.geom;
        value_vector(
            cell,
            |g, v| {
                let (jump, h) = (jump.row(geom.cell, g), material.row(geom.cell, g));
                h[mat[v]] * jump[lay[v]]
            },
            fe,
        );
        Ok(())
    }

    fn label(&self) -> &'static str {
        "InterfaceTransfer"
    }

    /// How many cell pairs face each other.
    fn detail(&self) -> String {
        format!("{} facing cell pair(s)", self.side_a.read().cell_count())
    }

    fn fespace(&self) -> Option<&Handle<SubFiniteElementSpace>> {
        Some(&self.side_a)
    }

    /// `fespace` is the first side; the second keeps the cells facing those kept,
    /// cell `i` of one facing cell `i` of the other.
    fn laid_on(&self, fespace: Handle<SubFiniteElementSpace>) -> Option<SubModel> {
        let (own, part) = (self.side_a.read().submesh(), fespace.read().submesh());
        let places = own.read().cells_in(&part.read());
        let (facing, interpolation, quadrature) = {
            let side = self.side_b.read();
            (side.submesh(), side.interpolation(), side.quadrature())
        };
        let (coords, element_type, color, kept) = {
            let zone = facing.read();
            let npc = zone.element_type().nodes_per_cell();
            let kept: Vec<NodeId> = zone
                .connectivity()
                .chunks_exact(npc)
                .zip(places)
                .filter(|&(_, place)| place != ABSENT_ROW)
                .flat_map(|(cell, _)| cell.iter().copied())
                .collect();
            (zone.coords(), zone.element_type(), zone.face_color(), kept)
        };
        let mut zone = SubMesh::from_connectivity(coords, element_type, kept)
            .expect("the facing cells are cells of the second side, on its Coords");
        zone.set_face_color(color);
        let side_b = SubFiniteElementSpace::new(Handle::new(zone), interpolation, quadrature)
            .expect("a definition that holds on a zone holds on part of its cells");
        Some(SubModel::InterfaceTransfer(Self {
            side_a: fespace,
            side_b: Handle::new(side_b),
            ..self.clone()
        }))
    }

    /// One coefficient per transferred quantity, named after it — `h_T`,
    /// `h_c_H2`, `h_u_x`.
    fn material_components(&self) -> Vec<String> {
        self.components
            .iter()
            .map(|(p, _)| coefficient_name(p))
            .collect()
    }

    /// A diagonal block: `+h ∫_Γ N_i N_j dΓ`, the stiffness of one side.
    fn element_stiffness(
        &self,
        cells: &[KernelCell],
        material: &SubElementField,
        lay: &ElementLayout,
        ke: &mut [f64],
    ) -> Result<()> {
        exchange_matrix(&cells[0], material, &lay.material, 1.0, ke);
        Ok(())
    }

    /// An off-diagonal block: `−h ∫_Γ N_i^row N_j^col dΓ`. The sign lives here
    /// rather than in a factor, because the two kernels are already distinct.
    fn coupling_element(
        &self,
        row_cells: &[KernelCell],
        _col_cells: &[KernelCell],
        material: &SubElementField,
        lay: &ElementLayout,
        ke: &mut [f64],
    ) -> Result<()> {
        // The facing cell's shape values are the row cell's: see `exchange_matrix`.
        exchange_matrix(&row_cells[0], material, &lay.material, -1.0, ke);
        Ok(())
    }
}

/// Verify that two boundary sub-meshes face each other cell for cell **and node
/// for node**, their paired nodes being co-located within `tol`.
///
/// Node-for-node matters as much as cell-for-cell: the coupling kernel pairs
/// `N_i` of one side with `N_j` of the other at a shared Gauss point, which is
/// only meaningful if local node `k` of a cell faces local node `k` of its
/// counterpart.
fn check_conforming_geometry(
    mesh_a: &Handle<SubMesh>,
    mesh_b: &Handle<SubMesh>,
    tol: f64,
) -> Result<()> {
    let (a, b) = (mesh_a.read(), mesh_b.read());
    if a.element_type() != b.element_type() {
        return Err(PyrucastError::Message(format!(
            "InterfaceTransfer: the two sides must carry the same element type — \
             {:?} facing {:?}",
            a.element_type(),
            b.element_type()
        )));
    }
    if a.cell_count() != b.cell_count() {
        return Err(PyrucastError::Message(format!(
            "InterfaceTransfer: the two sides must be conforming — {} cell(s) facing {}",
            a.cell_count(),
            b.cell_count()
        )));
    }
    let (coords_a_h, coords_b_h) = (a.coords(), b.coords());
    let (guard_a, guard_b) = (coords_a_h.read(), coords_b_h.read());
    let (coords_a, coords_b): (&Coords, &Coords) = (&guard_a, &guard_b);
    for (k, (&na, &nb)) in a.connectivity().iter().zip(b.connectivity()).enumerate() {
        let (pa, pb) = (coords_a.position(na)?, coords_b.position(nb)?);
        let d2: f64 = pa
            .iter()
            .zip(pb)
            .map(|(x, y)| (x - y) * (x - y))
            .sum::<f64>();
        if d2.sqrt() > tol {
            return Err(PyrucastError::Message(format!(
                "InterfaceTransfer: the interface is not node-conforming — the node pair at \
                 connectivity slot {k} is {:.3e} apart (tolerance {tol:.3e}). Local node `k` of \
                 a cell must face local node `k` of its counterpart.",
                d2.sqrt()
            )));
        }
    }
    Ok(())
}
