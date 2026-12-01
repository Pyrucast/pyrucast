//! The acoustic fluid, on what its matrices must get right.
//!
//! **The kernels.** On one prism of volume `V`, the stiffness is `Q₀/(ρc²)` on
//! the pressure, so a uniform pressure loads it by `V/(ρc²)` in all; the mass
//! couples `p` and `φ` through `Q₀/c²` (`V/c²` in all) and holds `−ρH` on
//! `φ`, whose rows sum to zero: a uniform potential moves no fluid.
//!
//! **Alone, the Helmholtz equation.** Eliminated, the fluid's two rows are
//! `HΦ = (ω²/c²) Q₀Φ`: its eigenvalues are those of the heat equation on the
//! same mesh, provided the solver leaves out the share of the mass on the rows
//! of `φ`, which carry no stiffness.
//!
//! **Coupled to a structure.** An elastic bar and a column of air, joined at
//! a wall, against the closed form of their coupled quarter waves: the
//! frequencies, and the sign of the pressure the wall feels.

use pyrucast::aggregate::Aggregate;
use pyrucast::atoms::{ElementType, Node};
use pyrucast::containers::finite_element_space::FiniteElementSpace;
use pyrucast::containers::matrix::Matrix;
use pyrucast::containers::mesh::{Mesh, SubMesh};
use pyrucast::containers::node_field::{NodeField, SubNodeField};
use pyrucast::coords::Coords;
use pyrucast::handle::Handle;
use pyrucast::models::symmetry::MaterialSymmetry;
use pyrucast::models::tensor::Kinematics;
use pyrucast::ops::element_field::StrainMeasure;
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
/// past the rows of `φ`, which carry no stiffness: without dropping their
/// share of the mass, a mode at λ = 0 per node of air would come first.
///
/// In SI units for air, `P/Φ = ρω²` reaches 1e6–1e7 on these modes: the
/// solver must weigh the two unknowns alike to find them.
#[test]
fn the_fluid_alone_is_the_helmholtz_equation() -> Result<()> {
    let (fes, opening) = duct(20)?;
    let (rho, c) = (RHO, C);
    let shift = (2.0 * std::f64::consts::PI * 100.0).powi(2);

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
    // The duct's first mode, a quarter wave: c/4L = 170 Hz, within the mesh.
    let f1 = fluid_modes[0].eigenvalue.sqrt() / (2.0 * std::f64::consts::PI);
    assert!((f1 - 170.0).abs() < 0.01 * 170.0, "first mode at {f1} Hz");
    Ok(())
}

/// An elastic bar clamped at `x = 0`, 0.1 m long (`E = 1e5`, `ρ_s = 10`,
/// `ν = 0`, held laterally: `c_s = 100 m/s`, a quarter wave at 250 Hz), then
/// 0.34 m of air open at its far end (a quarter wave at 250 Hz too), on a
/// 0.02 m square section, in HEX8 of 5 mm. The wall at `x = 0.1` is the face
/// of the bar, and the air is built on its nodes. Returns the model, its
/// materials, the wall's nodes and the wall `Mesh`, flipped when asked.
#[allow(clippy::type_complexity)]
fn bar_and_air(
    flipped: bool,
) -> Result<(
    pyrucast::containers::model::Model,
    pyrucast::containers::element_field::ElementField,
    Vec<Node>,
)> {
    let coords = Handle::new(Coords::new(3)?);
    let corner = |y: f64, z: f64| Node::create_in(coords.clone(), &[0.0, y, z]);
    let base: Vec<Node> = [(0.0, 0.0), (0.02, 0.0), (0.02, 0.02), (0.0, 0.02)]
        .iter()
        .map(|&(y, z)| corner(y, z))
        .collect::<Result<_>>()?;
    let mut section = Mesh::from_submesh(SubMesh::new(coords.clone(), ElementType::QUA4));
    section.add_cell(&base.iter().map(Node::id).collect::<Vec<_>>())?;
    let bar = pyrucast::ops::mesh::extrude(&section, &[0.1, 0.0, 0.0], 20, None)?;
    let at_wall =
        pyrucast::ops::mesh::points_on_plane(&bar, &[0.1, 0.0, 0.0], &[1.0, 0.0, 0.0], None)?;
    let skin = pyrucast::ops::mesh::skin(&bar, pyrucast::ops::mesh::skin::DEFAULT_ANGLE_DEG)?;
    let face =
        pyrucast::ops::mesh::consolidate(&pyrucast::ops::mesh::elements_on(&skin, &at_wall, true)?);
    let air = pyrucast::ops::mesh::extrude(&face, &[0.34, 0.0, 0.0], 68, None)?;
    let wall = if flipped {
        pyrucast::ops::mesh::invert(&face)?
    } else {
        face
    };

    let solid = model::elasticity(
        &FiniteElementSpace::lagrange1(&bar)?,
        Kinematics::Full3D,
        MaterialSymmetry::Isotropic,
        StrainMeasure::Linear,
    )?;
    let clamp =
        pyrucast::ops::mesh::points_on_plane(&bar, &[0.0, 0.0, 0.0], &[1.0, 0.0, 0.0], None)?;
    let held = model::dirichlet(&clamp, &solid, "u_x", Default::default())?
        .union(&model::dirichlet(&bar, &solid, "u_y", Default::default())?)?
        .union(&model::dirichlet(&bar, &solid, "u_z", Default::default())?)?;
    let fluid = model::acoustic_fluid(&FiniteElementSpace::lagrange1(&air)?)?;
    let opening =
        pyrucast::ops::mesh::points_on_plane(&air, &[0.44, 0.0, 0.0], &[1.0, 0.0, 0.0], None)?;
    let open = model::dirichlet(&opening, &fluid, "p", Default::default())?.union(
        &model::dirichlet(&opening, &fluid, "phi", Default::default())?,
    )?;
    let coupling = model::fluid_structure(&FiniteElementSpace::lagrange1(&wall)?, &solid, &fluid)?;

    let materials = pyrucast::ops::element_field::material_field(
        &solid,
        &[("E", 1e5), ("nu", 0.0), ("rho", 10.0)],
    )?
    .union(&pyrucast::ops::element_field::material_field(
        &fluid,
        &[("rho", RHO), ("c", C)],
    )?)?
    .union(&pyrucast::ops::element_field::material_field(
        &coupling,
        &[("rho_fluid", RHO)],
    )?)?;
    let model = solid
        .union(&held)?
        .union(&fluid)?
        .union(&open)?
        .union(&coupling)?;
    let wall_nodes =
        pyrucast::ops::mesh::points_on_plane(&wall, &[0.1, 0.0, 0.0], &[1.0, 0.0, 0.0], None)?;
    let nodes = (0..4)
        .map(|k| wall_nodes.node(0, k, 0))
        .collect::<Result<Vec<_>>>()?;
    Ok((model, materials, nodes))
}

/// The bar and the air couple through the wall into two modes that split the
/// two 250 Hz quarter waves. The closed form,
/// `E k_s cos(k_s L_s) cos(k_f L_f) = ρ c ω sin(k_s L_s) sin(k_f L_f)`, gives
/// 159.5323 and 340.4677 Hz, with `p/u_x = −E k_s cot(k_s L_s)` at the wall:
/// −6.40263e5 and +1.36643e6 Pa/m. The mesh is within 3.1e-4 on the
/// frequencies and 9.3e-4 on the ratio, whose **sign** says the normal points
/// out of the fluid. The wall given either way round gives the same modes:
/// the coupling orients it.
// ANCHOR: bar-and-air
#[test]
fn a_bar_and_a_column_of_air_split_their_quarter_waves() -> Result<()> {
    let expected = [(159.5323, -6.40263e5), (340.4677, 1.36643e6)];
    for flipped in [false, true] {
        let (model, materials, nodes) = bar_and_air(flipped)?;
        let k = pyrucast::ops::matrix::stiffness(&model, &materials)?;
        let m = pyrucast::ops::matrix::mass(&model, &materials)?;
        let shift = (2.0 * std::f64::consts::PI * 250.0).powi(2);
        let modes = pyrucast::ops::solver::eigen(&k, &m, 2, shift, Normalization::Mass)?;
        for (mode, (f_ref, ratio_ref)) in modes.iter().zip(expected) {
            let f = mode.eigenvalue.sqrt() / (2.0 * std::f64::consts::PI);
            let p = mode.shape.value(nodes[0].id(), "p")?;
            let ratio = p / mode.shape.value(nodes[0].id(), "u_x")?;
            assert!(
                (f - f_ref).abs() < 1e-3 * f_ref,
                "flipped = {flipped}: {f} Hz against {f_ref}"
            );
            assert!(
                (ratio - ratio_ref).abs() < 2e-3 * ratio_ref.abs(),
                "flipped = {flipped}: p/u_x = {ratio} against {ratio_ref}"
            );
        }
    }
    Ok(())
}
// ANCHOR_END: bar-and-air
