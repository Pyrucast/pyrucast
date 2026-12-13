//! Planar frame (portique) kernels — an oriented beam carrying **axial +
//! bending**, and **shear** when the section deforms in it.
//!
//! A `SEG2` element in a 2-D configuration with **three** DOFs per node: the
//! in-plane displacement `u_x, u_y` and the rotation `rz`. The local stiffness
//! combines a truss axial term `E·A/L` with the exact bending block
//! [`bending_4x4`](crate::models::beam::bending_4x4), in `E·I` and — when the
//! section deforms in shear — `G·A_s`, then is rotated to the
//! global frame by `K = Tᵀ K_loc T` where `T` is built from the element's
//! direction cosines — so any orientation in the plane works.
//!
//! Primal `u_x, u_y, rz`; dual `f_x, f_y, m_z`. Material components `E`, `A`,
//! `I`, and `G`, `A_s` with shear. Besides the stiffness it assembles the consistent **mass**
//! (translational `ρA` + rotary `ρI`, optional `rho`) and the **geometric
//! stiffness** under the axial force `N` (linear-element forms, rotated `Tᵀ·T`).
//!
//! ## What is left here
//!
//! Only the 2-D configuration's kernels, driven by
//! [`Beam`](crate::models::beam::Beam). The physics itself
//! lives there: a plane frame is a beam in a 2-D configuration, not a model of
//! its own — everything that used to distinguish it (three DOFs per node, an
//! axial term, a rotation to the global axes) follows from the dimension of the
//! mesh. What remains is what is genuinely two-dimensional: the local closed
//! forms and the rotation that carries them to the global axes.

use crate::error::{PyrucastError, Result};
use crate::models::CellGeom;

/// Local 6×6 frame stiffness (DOFs `[u'_A, w'_A, θ_A, u'_B, w'_B, θ_B]`) from
/// `E·A`, `E·I`, `G·A_s` (`None` without shear: `Φ = 0`) and length `L`.
fn local_stiffness(ea: f64, ei: f64, gas: Option<f64>, l: f64) -> [[f64; 6]; 6] {
    let mut k = [[0.0_f64; 6]; 6];
    // Axial (E·A/L) couples u'_A (0) and u'_B (3).
    let ka = ea / l;
    k[0][0] += ka;
    k[3][3] += ka;
    k[0][3] -= ka;
    k[3][0] -= ka;
    // Bending **and** shear together, from the exact Timoshenko block: it
    // solves the two coupled equations in closed form rather than
    // approximating them with a linear element and a reduced quadrature.
    let b = crate::models::beam::bending_4x4(ei, gas, l);
    let idx = [1usize, 2, 4, 5]; // [w'_A, θ_A, w'_B, θ_B]
    for (a, &ia) in idx.iter().enumerate() {
        for (c, &ic) in idx.iter().enumerate() {
            k[ia][ic] += b[a][c];
        }
    }
    k
}

/// Rotation `T` (6×6) mapping global DOFs to local: per node
/// `[[c, s, 0], [−s, c, 0], [0, 0, 1]]`.
fn rotation(c: f64, s: f64) -> [[f64; 6]; 6] {
    let mut t = [[0.0_f64; 6]; 6];
    for node in 0..2 {
        let o = node * 3;
        t[o][o] = c;
        t[o][o + 1] = s;
        t[o + 1][o] = -s;
        t[o + 1][o + 1] = c;
        t[o + 2][o + 2] = 1.0;
    }
    t
}

/// `A · B` for 6×6 matrices.
fn matmul(a: &[[f64; 6]; 6], b: &[[f64; 6]; 6]) -> [[f64; 6]; 6] {
    let mut out = [[0.0_f64; 6]; 6];
    for i in 0..6 {
        for j in 0..6 {
            let mut acc = 0.0;
            for k in 0..6 {
                acc += a[i][k] * b[k][j];
            }
            out[i][j] = acc;
        }
    }
    out
}

/// Element kernel: local frame stiffness `K = Tᵀ K_loc T` of one 2-node frame
/// element, written into `ke` (flat row-major 6×6, **node-major / variable-minor**
/// dof order `dof = node·3 + var`). Pure and sequential — driven in parallel by
/// [`crate::models::kernel::assemble_block`]. `gas` is the shear stiffness
/// `G·A_s`; `None` is a section that does not deform in shear (`Φ = 0`).
///
/// ```
/// # use pyrucast::aggregate::Aggregate;
/// # use pyrucast::atoms::{ElementType, Node};
/// # use pyrucast::containers::element_field::SubElementField;
/// # use pyrucast::containers::finite_element_space::FiniteElementSpace;
/// # use pyrucast::containers::matrix::{DofOrdering, Symmetry};
/// # use pyrucast::containers::mesh::{Mesh, SubMesh};
/// # use pyrucast::coords::Coords;
/// # use pyrucast::handle::Handle;
/// # use pyrucast::models::kernel::assemble_block;
/// # let coords = Handle::new(Coords::new(2).unwrap());
/// # let n: Vec<Node> = [[0.0, 0.0], [2.0, 0.0]]
/// #     .iter().map(|p| Node::create_in(coords.clone(), p).unwrap()).collect();
/// # let mut sm = SubMesh::new(coords.clone(), ElementType::SEG2);
/// # sm.add_cell(&[n[0].id(), n[1].id()]).unwrap();
/// # let fes = FiniteElementSpace::lagrange1(&Mesh::from_submesh(sm)).unwrap();
/// # let zone = fes.get(0).unwrap();
/// # let support = pyrucast::containers::mesh::SubMesh::to_poi1(&zone.read().submesh());
/// # let mat = Handle::new(SubElementField::from_uniform_per_component(
/// #     zone.clone(),
/// #     vec!["E".into(), "A".into(), "I".into(), "A_s".into(), "G".into()],
/// #     &[210000.0, 0.01, 1e-05, 0.008, 80000.0]).unwrap());
/// # let dof_names = || (vec!["f_x".to_string(), "f_y".to_string(), "m_z".to_string()], vec!["u_x".to_string(), "u_y".to_string(), "r_z".to_string()]);
/// # use pyrucast::models::frame;
/// let (duals, primals) = dof_names();
/// let block = assemble_block(
///     std::slice::from_ref(&zone), &support, &support, duals, primals,
///     DofOrdering::NodesThenVars, Symmetry::Full, &mat, None,
///     // The kernel takes the section constants, not the field: the physics
///     // is what reads its contract, the kernel only does the maths.
///     |cells, m, s, ke| frame::element_stiffness(
///         &cells[0].geom, 210000.0 * 0.01, 210000.0 * 1e-05, Some(80000.0 * 0.008), ke),
/// )?;
/// // A plane frame: axial and bending, brought back to the global axes.
/// assert_eq!((block.n_rows(), block.n_cols()), (6, 6));
/// // The raw sum of the entries is not zero: the DOFs mix translations and
/// // rotations, and only the **translation** mode is rigid. The symmetry,
/// // proper to any stiffness, is checked instead.
/// let d = block.to_dmatrix()?;
/// assert!((&d - d.transpose()).amax() < 1e-6);
/// # Ok::<(), pyrucast::PyrucastError>(())
/// ```
pub fn element_stiffness(
    geom: &CellGeom,
    ea: f64,
    ei: f64,
    gas: Option<f64>,
    ke: &mut [f64],
) -> Result<()> {
    let (l, c, s) = cell_frame(geom)?;
    let kl = local_stiffness(ea, ei, gas, l);
    let t = rotation(c, s);
    // K_global = Tᵀ · K_loc · T.
    let kg = matmul(&transpose(&t), &matmul(&kl, &t));

    for r in 0..6 {
        for col in 0..6 {
            ke[r * 6 + col] = kg[r][col];
        }
    }
    Ok(())
}

/// Transpose of a 6×6 matrix.
fn transpose(a: &[[f64; 6]; 6]) -> [[f64; 6]; 6] {
    let mut out = [[0.0_f64; 6]; 6];
    for i in 0..6 {
        for j in 0..6 {
            out[i][j] = a[j][i];
        }
    }
    out
}

/// Local 6×6 **consistent mass** (linear element): `(ρAL/6)[[2,1],[1,2]]` on each
/// translation (`u'`, `w'`) and `(ρIL/6)[[2,1],[1,2]]` on the rotation `θ`
/// (rotary inertia). No translation–rotation coupling for the linear kinematics.
fn local_mass(rho_a: f64, rho_i: f64, ei: f64, gas: Option<f64>, l: f64) -> [[f64; 6]; 6] {
    let mut m = [[0.0_f64; 6]; 6];
    // Axial: a bar's consistent mass, `(ρAL/6)[[2,1],[1,2]]`, exact for the
    // linear axial field the element really carries.
    let ma = rho_a * l / 6.0;
    m[0][0] += 2.0 * ma;
    m[3][3] += 2.0 * ma;
    m[0][3] += ma;
    m[3][0] += ma;
    // Bending: the exact element's own consistent mass, on [w'_A, θ_A, w'_B, θ_B].
    let b = crate::models::beam::mass_4x4(rho_a, rho_i, ei, gas, l);
    let idx = [1usize, 2, 4, 5];
    for (a, &ia) in idx.iter().enumerate() {
        for (c, &ic) in idx.iter().enumerate() {
            m[ia][ic] += b[a][c];
        }
    }
    m
}

/// Local 6×6 **geometric stiffness** of the beam-column under axial force `N`:
/// `(N/L)[[1,−1],[−1,1]]` on the transverse translations `w'` (indices 1, 4);
/// the axial and rotation DOFs carry no geometric term for the linear element.
fn local_geometric(n: f64, l: f64) -> [[f64; 6]; 6] {
    let mut k = [[0.0_f64; 6]; 6];
    let g = n / l;
    k[1][1] += g;
    k[4][4] += g;
    k[1][4] -= g;
    k[4][1] -= g;
    k
}

/// Length + direction cosines of one frame `SEG2` cell.
fn cell_frame(geom: &CellGeom) -> Result<(f64, f64, f64)> {
    let xa = geom.node_coord(0);
    let xb = geom.node_coord(1);
    let (dx, dy) = (xb[0] - xa[0], xb[1] - xa[1]);
    let l = (dx * dx + dy * dy).sqrt();
    // The `Result` guarded emptiness: we divided by `l` without testing it, and a
    // degenerate cell returned `Ok(NaN, NaN, NaN)`. Now it guards.
    if l <= f64::EPSILON {
        return Err(PyrucastError::Message(format!(
            "Frame: cell {} has zero length",
            geom.cell
        )));
    }
    Ok((l, dx / l, dy / l))
}

/// Element kernel: local frame **consistent mass** `M = Tᵀ M_loc T` (Cast3M
/// `MASS`), from density `rho`, area `A` and second moment `I`. Same `ke` layout
/// as [`element_stiffness`].
///
/// ```
/// # use pyrucast::aggregate::Aggregate;
/// # use pyrucast::atoms::{ElementType, Node};
/// # use pyrucast::containers::element_field::SubElementField;
/// # use pyrucast::containers::finite_element_space::FiniteElementSpace;
/// # use pyrucast::containers::matrix::{DofOrdering, Symmetry};
/// # use pyrucast::containers::mesh::{Mesh, SubMesh};
/// # use pyrucast::coords::Coords;
/// # use pyrucast::handle::Handle;
/// # use pyrucast::models::kernel::assemble_block;
/// # let coords = Handle::new(Coords::new(2).unwrap());
/// # let n: Vec<Node> = [[0.0, 0.0], [2.0, 0.0]]
/// #     .iter().map(|p| Node::create_in(coords.clone(), p).unwrap()).collect();
/// # let mut sm = SubMesh::new(coords.clone(), ElementType::SEG2);
/// # sm.add_cell(&[n[0].id(), n[1].id()]).unwrap();
/// # let fes = FiniteElementSpace::lagrange1(&Mesh::from_submesh(sm)).unwrap();
/// # let zone = fes.get(0).unwrap();
/// # let support = pyrucast::containers::mesh::SubMesh::to_poi1(&zone.read().submesh());
/// # let mat = Handle::new(SubElementField::from_uniform_per_component(
/// #     zone.clone(), vec!["rho".into(), "A".into(), "I".into(), "E".into(), "A_s".into()], &[3.0, 0.01, 1e-05, 210000.0, 0.008]).unwrap());
/// # let dof_names = || (vec!["f_x".to_string(), "f_y".to_string(), "m_z".to_string()], vec!["u_x".to_string(), "u_y".to_string(), "r_z".to_string()]);
/// # use pyrucast::models::frame;
/// let (duals, primals) = dof_names();
/// let block = assemble_block(
///     std::slice::from_ref(&zone), &support, &support, duals, primals,
///     DofOrdering::NodesThenVars, Symmetry::Full, &mat, None,
///     |cells, m, s, ke| frame::element_mass(
///         &cells[0].geom, 3.0 * 0.01, 3.0 * 1e-05, 210000.0 * 1e-05,
///         Some(80000.0 * 0.008), ke),
/// )?;
/// assert_eq!((block.n_rows(), block.n_cols()), (6, 6));
/// # Ok::<(), pyrucast::PyrucastError>(())
/// ```
pub fn element_mass(
    geom: &CellGeom,
    rho_a: f64,
    rho_i: f64,
    ei: f64,
    gas: Option<f64>,
    ke: &mut [f64],
) -> Result<()> {
    let (l, c, s) = cell_frame(geom)?;
    let ml = local_mass(rho_a, rho_i, ei, gas, l);
    let t = rotation(c, s);
    write_6x6(ke, &matmul(&transpose(&t), &matmul(&ml, &t)));
    Ok(())
}

/// Element kernel: local frame **geometric stiffness** `K_g = Tᵀ K_loc T`
/// (Cast3M `KSIG`), from the axial force `N` (state component `N`). Same `ke`
/// layout as [`element_stiffness`].
///
/// ```
/// # use pyrucast::aggregate::Aggregate;
/// # use pyrucast::atoms::{ElementType, Node};
/// # use pyrucast::containers::element_field::SubElementField;
/// # use pyrucast::containers::finite_element_space::FiniteElementSpace;
/// # use pyrucast::containers::matrix::{DofOrdering, Symmetry};
/// # use pyrucast::containers::mesh::{Mesh, SubMesh};
/// # use pyrucast::coords::Coords;
/// # use pyrucast::handle::Handle;
/// # use pyrucast::models::kernel::assemble_block;
/// # let coords = Handle::new(Coords::new(2).unwrap());
/// # let n: Vec<Node> = [[0.0, 0.0], [2.0, 0.0]]
/// #     .iter().map(|p| Node::create_in(coords.clone(), p).unwrap()).collect();
/// # let mut sm = SubMesh::new(coords.clone(), ElementType::SEG2);
/// # sm.add_cell(&[n[0].id(), n[1].id()]).unwrap();
/// # let fes = FiniteElementSpace::lagrange1(&Mesh::from_submesh(sm)).unwrap();
/// # let zone = fes.get(0).unwrap();
/// # let support = pyrucast::containers::mesh::SubMesh::to_poi1(&zone.read().submesh());
/// # let mat = Handle::new(SubElementField::from_uniform_per_component(
/// #     zone.clone(), vec!["N".into()], &[100.0]).unwrap());
/// # let dof_names = || (vec!["f_x".to_string(), "f_y".to_string(), "m_z".to_string()], vec!["u_x".to_string(), "u_y".to_string(), "r_z".to_string()]);
/// # use pyrucast::models::frame;
/// let (duals, primals) = dof_names();
/// let block = assemble_block(
///     std::slice::from_ref(&zone), &support, &support, duals, primals,
///     DofOrdering::NodesThenVars, Symmetry::Full, &mat, Some(&mat),
///     |cells, m, s, ke| frame::element_geometric(&cells[0].geom, 100.0, ke),
/// )?;
/// let total: f64 = block.iter_entries()?.into_iter().map(|(_, _, _, _, v)| v).sum();
/// // It is this matrix's sign that decides the critical load.
/// assert!(total.abs() < 1e-6);
/// # Ok::<(), pyrucast::PyrucastError>(())
/// ```
pub fn element_geometric(geom: &CellGeom, n: f64, ke: &mut [f64]) -> Result<()> {
    let (l, c, s) = cell_frame(geom)?;
    let kl = local_geometric(n, l);
    let t = rotation(c, s);
    write_6x6(ke, &matmul(&transpose(&t), &matmul(&kl, &t)));
    Ok(())
}

/// Scatter a 6×6 matrix into the flat row-major `ke` (accumulating).
fn write_6x6(ke: &mut [f64], m: &[[f64; 6]; 6]) {
    for (r, row) in m.iter().enumerate() {
        for (col, v) in row.iter().enumerate() {
            ke[r * 6 + col] += v;
        }
    }
}

// ─── Unit tests ──────────────────────────────────────────────────────────────
