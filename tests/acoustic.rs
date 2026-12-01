//! The acoustic fluid, on what its matrices must get right.
//!
//! **The kernels.** On one prism of volume `V`, the stiffness is `Q₀/(ρc²)` on
//! the pressure, so a uniform pressure loads it by `V/(ρc²)` in all; the mass
//! couples `p` and `φ` through `Q₀/c²` (`V/c²` in all) and holds `−ρH` on
//! `φ`, whose rows sum to zero: a uniform potential moves no fluid.
//!
//! **Alone, the Helmholtz equation.** Eliminated, the fluid's two rows are
//! `HΦ = (ω²/c²) Q₀Φ`: its eigenvalues are those of the heat equation on the
//! same mesh, provided the solver leaves out the rows of `φ`, which carry no
//! stiffness.

use pyrucast::aggregate::Aggregate;
use pyrucast::atoms::{ElementType, Node};
use pyrucast::containers::finite_element_space::FiniteElementSpace;
use pyrucast::containers::matrix::Matrix;
use pyrucast::containers::mesh::{Mesh, SubMesh};
use pyrucast::containers::node_field::{NodeField, SubNodeField};
use pyrucast::coords::Coords;
use pyrucast::handle::Handle;
use pyrucast::models::symmetry::MaterialSymmetry;
use pyrucast::ops::model;
use pyrucast::ops::solver::Normalization;
use pyrucast::Result;

const RHO: f64 = 1.2;
const C: f64 = 340.0;

/// `A·x` for `x` uniform on one unknown of `nodes`, summed over each dual row.
fn row_sums(a: &Matrix, nodes: &[Node], var: &str) -> Result<(f64, f64)> {
    let sm = Handle::new(SubMesh::poi1_from_nodes(nodes)?);
    let mut field = SubNodeField::from_poi1(&sm, vec!["p".into(), "phi".into()])?;
    for node in nodes {
        field.set_value(node.id(), var, 1.0)?;
    }
    let ax = a.mul_field(&NodeField::from_sub(field))?;
    let (mut f_p, mut f_phi) = (0.0, 0.0);
    for node in nodes {
        f_p += ax.value(node.id(), "f_p")?;
        f_phi += ax.value(node.id(), "f_phi").unwrap_or(0.0);
    }
    Ok((f_p, f_phi))
}

#[test]
fn the_kernels_of_one_prism_add_up() -> Result<()> {
    let coords = Handle::new(Coords::new(3)?);
    let (base, height) = ([[0.0, 0.0], [2.0, 0.0], [0.5, 1.5]], 0.7);
    let nodes: Vec<Node> = [0.0, height]
        .iter()
        .flat_map(|&z| base.map(|[x, y]| [x, y, z]))
        .map(|p| Node::create_in(coords.clone(), &p))
        .collect::<Result<_>>()?;
    let volume = 0.5 * 2.0 * 1.5 * height;
    let mut sm = SubMesh::new(coords.clone(), ElementType::PENTA6);
    sm.add_cell(&nodes.iter().map(Node::id).collect::<Vec<_>>())?;
    let fes = FiniteElementSpace::lagrange1(&Mesh::from_submesh(sm))?;
    let air = model::acoustic_fluid(&fes)?;
    let materials = pyrucast::ops::element_field::material_field(&air, &[("rho", RHO), ("c", C)])?;
    let k = pyrucast::ops::matrix::stiffness(&air, &materials)?;
    let m = pyrucast::ops::matrix::mass(&air, &materials)?;

    let close = |got: f64, want: f64| (got - want).abs() <= 1e-12 * want.abs().max(1e-300);
    // The stiffness: a uniform pressure, `V/(ρc²)`.
    let (k_p, _) = row_sums(&k, &nodes, "p")?;
    assert!(close(k_p, volume / (RHO * C * C)), "K·1_p sums to {k_p}");
    // The mass, a uniform pressure: nothing on `p`, `V/c²` on `φ`.
    let (m_pp, m_phi_p) = row_sums(&m, &nodes, "p")?;
    assert_eq!(m_pp, 0.0, "the pressure has no mass of its own");
    assert!(
        close(m_phi_p, volume / (C * C)),
        "M·1_p sums to {m_phi_p} on phi"
    );
    // A uniform potential: `V/c²` on `p`, nothing on `φ` (∇1 = 0).
    let (m_p_phi, m_phiphi) = row_sums(&m, &nodes, "phi")?;
    assert!(
        close(m_p_phi, volume / (C * C)),
        "M·1_phi sums to {m_p_phi} on p"
    );
    assert!(
        m_phiphi.abs() < 1e-12 * RHO * volume,
        "a uniform potential moves no fluid: {m_phiphi}"
    );
    Ok(())
}

/// A duct of air, 0.5 m long with a 0.1 m square section, closed at one end
/// and open at the other (`p = φ = 0`), in PENTA6. Returns the mesh, the
/// opening and the volume FE space.
fn duct(layers: usize) -> Result<(FiniteElementSpace, Mesh)> {
    let coords = Handle::new(Coords::new(3)?);
    let corner = |y: f64, z: f64| Node::create_in(coords.clone(), &[0.0, y, z]);
    let (a, b, c, d) = (
        corner(0.0, 0.0)?,
        corner(0.1, 0.0)?,
        corner(0.1, 0.1)?,
        corner(0.0, 0.1)?,
    );
    let mut section = Mesh::from_submesh(SubMesh::new(coords.clone(), ElementType::TRI3));
    section.add_cell(&[a.id(), b.id(), c.id()])?;
    section.add_cell(&[a.id(), c.id(), d.id()])?;
    let volume = pyrucast::ops::mesh::extrude(&section, &[0.5, 0.0, 0.0], layers, None)?;
    let opening =
        pyrucast::ops::mesh::points_on_plane(&volume, &[0.5, 0.0, 0.0], &[1.0, 0.0, 0.0], None)?;
    Ok((FiniteElementSpace::lagrange1(&volume)?, opening))
}

/// The fluid alone gives back the eigenvalues of the heat equation with
/// `k = 1`, `ρc_p = 1/c²` on the same mesh: eliminated, its two rows are the
/// Helmholtz equation `HΦ = (ω²/c²) Q₀Φ`. This takes the eigenvalue solver
/// past the rows of `φ`, which carry no stiffness: without dropping them, a
/// mode at λ = 0 per node of air would come first.
///
/// The units make the pressure and the potential of comparable sizes
/// (`ρ = 1`, `c = 1`: `P/Φ = ρω²` stays below 300 on these modes). In SI
/// units for air, `P/Φ` reaches 1e6–1e7 and the solver loses `Φ`: see the
/// limitations of [`pyrucast::ops::solver::eigen`].
#[test]
fn the_fluid_alone_is_the_helmholtz_equation() -> Result<()> {
    let (fes, opening) = duct(20)?;
    let (rho, c) = (1.0, 1.0);
    let shift = (2.0 * std::f64::consts::PI * 0.3).powi(2);

    let air = model::acoustic_fluid(&fes)?;
    let open = model::dirichlet(&opening, &air, "p", Default::default())?.union(
        &model::dirichlet(&opening, &air, "phi", Default::default())?,
    )?;
    let fluid = air.union(&open)?;
    let materials = pyrucast::ops::element_field::material_field(&air, &[("rho", rho), ("c", c)])?;
    let k = pyrucast::ops::matrix::stiffness(&fluid, &materials)?;
    let m = pyrucast::ops::matrix::mass(&air, &materials)?;
    let fluid_modes = pyrucast::ops::solver::eigen(&k, &m, 4, shift, Normalization::Mass)?;

    let heat = model::heat_conduction(&fes, MaterialSymmetry::Isotropic)?;
    let held = heat.union(&model::dirichlet(&opening, &heat, "T", Default::default())?)?;
    let heat_materials = pyrucast::ops::element_field::material_field(
        &heat,
        &[("k", 1.0), ("rho", 1.0), ("cp", 1.0 / (c * c))],
    )?;
    let k = pyrucast::ops::matrix::stiffness(&held, &heat_materials)?;
    let m = pyrucast::ops::matrix::mass(&heat, &heat_materials)?;
    let heat_modes = pyrucast::ops::solver::eigen(&k, &m, 4, shift, Normalization::Mass)?;

    for (fluid, heat) in fluid_modes.iter().zip(&heat_modes) {
        let (lf, lh) = (fluid.eigenvalue, heat.eigenvalue);
        assert!((lf - lh).abs() < 1e-9 * lh, "fluid λ = {lf}, heat λ = {lh}");
    }
    // The duct's first mode, a quarter wave: c/4L = 0.5 Hz, within the mesh.
    let f1 = fluid_modes[0].eigenvalue.sqrt() / (2.0 * std::f64::consts::PI);
    assert!((f1 - 0.5).abs() < 0.01 * 0.5, "first mode at {f1} Hz");
    Ok(())
}
