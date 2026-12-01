//! Shells, on the things a shell element must get right — for both
//! formulations, since they answer the same question two ways.
//!
//! **Bending.** A clamped square plate under a uniform load has a textbook
//! deflection `w = α·qa⁴/D` with `α = 0.00126` and `D = Eh³/12(1−ν²)`. A mesh of
//! bilinear facets converges to it from below; the test asks for the right value
//! within the discretisation error, and for **convergence** as the mesh refines.
//!
//! **Not locking.** As the plate thins, the transverse-shear stiffness overwhelms
//! the bending one by `1/h²`. Integrated fully, a Reissner-Mindlin element then
//! refuses to bend at all — shear locking — and the deflection collapses towards
//! zero however fine the mesh. Reduced integration is the cure, and the test that
//! proves it works is the only one that matters there: the **normalised**
//! deflection `w·D/qa⁴` must stay put as the thickness falls by two decades. A
//! locking element fails it by orders of magnitude.
//!
//! A discrete Kirchhoff element has no shear term at all, so it cannot lock —
//! and the test says so far more sharply: its normalised deflection is not merely
//! stable, it is *invariant* to machine precision, the thickness entering the
//! bending stiffness as a single factor `h³` and nowhere else.
//!
//! Membrane behaviour is checked separately, and so is the drilling degree of
//! freedom — which must remove the singularity **without** resisting a rigid
//! rotation of the facet about its own normal.
//!
//! Single source for the « coques » examples of the book; runs under
//! `cargo test`.

// ANCHOR: example
use pyrucast::aggregate::Aggregate;
use pyrucast::atoms::{ElementType, Node};
use pyrucast::containers::finite_element_space::FiniteElementSpace;
use pyrucast::containers::mesh::{Mesh, SubMesh};
use pyrucast::containers::model::Model;
use pyrucast::containers::node_field::{NodeField, SubNodeField};
use pyrucast::coords::Coords;
use pyrucast::handle::Handle;
use pyrucast::models::shell::ShellFormulation;
use pyrucast::models::symmetry::MaterialSymmetry;
use pyrucast::ops::model;
use pyrucast::ops::solver::solve;
use pyrucast::Result;

const E: f64 = 210_000.0;
const NU: f64 = 0.3;
/// Side of the square plate.
const A: f64 = 1.0;
/// Uniform transverse pressure.
const Q: f64 = 1.0;

#[test]
fn a_clamped_plate_matches_its_textbook_deflection() -> Result<()> {
    let h = 0.01; // thin enough to compare with plate theory, thick enough to be safe
    let w = central_deflection(12, h, ShellFormulation::Thick, ElementType::QUA4)?;
    // Timoshenko & Woinowsky-Krieger: w_max = 0.00126 · qa⁴/D.
    let d = E * h * h * h / (12.0 * (1.0 - NU * NU));
    let exact = 0.00126 * Q * A.powi(4) / d;
    assert!(
        (w - exact).abs() < 0.06 * exact,
        "central deflection {w}, textbook {exact}"
    );
    Ok(())
}
// ANCHOR_END: example

/// The same plate, by the discrete Kirchhoff quadrangle (DKQ). A thin-plate
/// element compared with a thin-plate solution: the agreement should be better
/// than the Mindlin facet's, not merely comparable.
// ANCHOR: kirchhoff
#[test]
fn a_clamped_plate_matches_its_textbook_deflection_in_discrete_kirchhoff() -> Result<()> {
    let h = 0.01;
    let d = E * h * h * h / (12.0 * (1.0 - NU * NU));
    let exact = 0.00126 * Q * A.powi(4) / d;
    for element in [ElementType::QUA4, ElementType::TRI3] {
        let w = central_deflection(12, h, ShellFormulation::Kirchhoff, element)?;
        assert!(
            (w - exact).abs() < 0.03 * exact,
            "{element:?}: central deflection {w}, textbook {exact}"
        );
    }
    Ok(())
}
// ANCHOR_END: kirchhoff

/// **The** test for a discrete Kirchhoff element, and it is a stronger statement
/// than the Mindlin one: there is no shear term to overwhelm the bending, so the
/// normalised deflection does not merely *settle* as the plate thins — it does
/// not move at all. The thickness enters the bending stiffness as one factor
/// `h³`, and the pure-bending problem is therefore exactly scale-free.
#[test]
fn the_discrete_kirchhoff_element_has_nothing_to_lock() -> Result<()> {
    for element in [ElementType::QUA4, ElementType::TRI3] {
        let mut normalised = Vec::new();
        for h in [0.05, 0.01, 0.002, 0.0005] {
            let w = central_deflection(8, h, ShellFormulation::Kirchhoff, element)?;
            let d = E * h * h * h / (12.0 * (1.0 - NU * NU));
            normalised.push(w * d / (Q * A.powi(4)));
        }
        let first = normalised[0];
        for &v in &normalised[1..] {
            assert!(
                (v - first).abs() < 1e-6 * first,
                "{element:?}: the normalised deflection must be thickness-invariant: \
                 {normalised:?}"
            );
        }
    }
    Ok(())
}

/// The discrete Kirchhoff plate converges too — but **not** from below, and the
/// test says so on purpose.
///
/// The Mindlin facet is a compatible displacement model, so its energy is bounded
/// and its deflection can only rise towards the answer. A discrete Kirchhoff
/// element is not: eliminating the mid-side rotations under constraints that hold
/// only at points leaves an interpolation that is not continuous across an edge,
/// and the variational bound goes with it. So the statement to check is
/// convergence *itself* — each refinement lands closer to the exact value, and
/// the steps shrink — not the side it arrives from.
#[test]
fn the_discrete_kirchhoff_deflection_converges_with_the_mesh() -> Result<()> {
    let h = 0.01;
    let d = E * h * h * h / (12.0 * (1.0 - NU * NU));
    let exact = 0.00126 * Q * A.powi(4) / d;
    for element in [ElementType::QUA4, ElementType::TRI3] {
        let coarse = central_deflection(4, h, ShellFormulation::Kirchhoff, element)?;
        let medium = central_deflection(8, h, ShellFormulation::Kirchhoff, element)?;
        let fine = central_deflection(16, h, ShellFormulation::Kirchhoff, element)?;
        let error = |w: f64| (w - exact).abs();
        assert!(
            error(fine) < error(medium) && error(medium) < error(coarse),
            "{element:?}: {coarse} {medium} {fine}, towards {exact}"
        );
        let (first, second) = ((medium - coarse).abs(), (fine - medium).abs());
        assert!(
            second < 0.5 * first,
            "{element:?}: the increments must shrink: {coarse} {medium} {fine}"
        );
    }
    Ok(())
}

/// The deflection must **converge** as the mesh refines, and from below — a
/// displacement formulation is too stiff, and gets less so.
#[test]
fn the_deflection_converges_with_the_mesh() -> Result<()> {
    let h = 0.01;
    let coarse = central_deflection(4, h, ShellFormulation::Thick, ElementType::QUA4)?;
    let medium = central_deflection(8, h, ShellFormulation::Thick, ElementType::QUA4)?;
    let fine = central_deflection(16, h, ShellFormulation::Thick, ElementType::QUA4)?;
    assert!(coarse < medium && medium < fine, "{coarse} {medium} {fine}");
    // …and the increments shrink: the sequence is converging, not drifting.
    assert!(
        fine - medium < 0.5 * (medium - coarse),
        "the increments must shrink: {coarse} {medium} {fine}"
    );
    Ok(())
}

/// **The** test for a Mindlin element. Normalised by the plate stiffness, the
/// deflection of a thin plate is a constant of the theory — independent of the
/// thickness. An element that locks loses it by orders of magnitude as `h`
/// falls; reduced integration of the shear is what keeps it.
#[test]
fn the_element_does_not_lock_as_the_plate_thins() -> Result<()> {
    let mut normalised = Vec::new();
    for h in [0.05, 0.01, 0.002, 0.0005] {
        let w = central_deflection(8, h, ShellFormulation::Thick, ElementType::QUA4)?;
        let d = E * h * h * h / (12.0 * (1.0 - NU * NU));
        normalised.push(w * d / (Q * A.powi(4)));
    }
    let (first, last) = (normalised[0], *normalised.last().unwrap());
    // Thin-plate theory is the limit, so the sequence settles rather than
    // collapsing. A locking element would send `last` towards zero.
    assert!(
        last > 0.5 * first,
        "the normalised deflection collapsed — the element locks: {normalised:?}"
    );
    // And the two thinnest agree closely: the limit has been reached.
    let (a, b) = (normalised[2], normalised[3]);
    assert!(
        (a - b).abs() < 0.05 * a,
        "the thin limit must settle: {normalised:?}"
    );
    Ok(())
}

/// A shell carries membrane forces too: stretched in its own plane, it must
/// behave as a plane-stress sheet, `u = NL/(Eh)`.
///
/// Both formulations answer, and must answer **identically**: the membrane term
/// owes nothing to the bending theory and is one shared routine, so a difference
/// here would mean one of them had grown a private copy.
#[test]
fn a_stretched_shell_behaves_as_a_membrane() -> Result<()> {
    for formulation in [ShellFormulation::Thick, ShellFormulation::Kirchhoff] {
        membrane_stretch(formulation)?;
    }
    Ok(())
}

fn membrane_stretch(formulation: ShellFormulation) -> Result<()> {
    let h = 0.02;
    let (grid, fes, coords, n) = plate(4, ElementType::QUA4)?;
    let idx = |i: usize, j: usize| j * (n + 1) + i;

    let mut model = model::shell(&fes, formulation, MaterialSymmetry::Isotropic)?;
    // Roller on the x = 0 edge (u_x), one point pinned in y and z, and every
    // rotation held: a pure membrane state.
    let left: Vec<Node> = (0..=n).map(|j| grid[idx(0, j)].clone()).collect();
    model = model.union(&clamp(&model, &left, "u_x")?)?;
    let bottom: Vec<Node> = (0..=n).map(|i| grid[idx(i, 0)].clone()).collect();
    model = model.union(&clamp(&model, &bottom, "u_y")?)?;
    let all: Vec<Node> = grid.clone();
    for var in ["u_z", "r_x", "r_y", "r_z"] {
        model = model.union(&clamp(&model, &all, var)?)?;
    }
    // A uniform traction on the x = 1 edge.
    let mut edge = Mesh::from_submesh(SubMesh::new(coords.clone(), ElementType::SEG2));
    for j in 0..n {
        edge.add_cell(&[grid[idx(n, j)].id(), grid[idx(n, j + 1)].id()])?;
    }
    let edge_fes = FiniteElementSpace::lagrange1(&edge)?;
    model = model.union(&model::flux(&edge_fes, &model, "f_x")?)?;

    let materials = pyrucast::ops::element_field::material_field(
        &model,
        &[("E", E), ("nu", NU), ("h", h), ("phi_f_x", Q * h)],
    )?;
    let traction = pyrucast::ops::node_field::external_forces(&model, &materials)?;

    let k = pyrucast::ops::matrix::stiffness(&model, &materials)?;
    let solution = solve(&k, &traction)?;

    // Uniaxial stress σ = q (the traction per unit thickness), so u(1) = σ·L/E.
    let u = solution.value(grid[idx(n, n)].id(), "u_x")?;
    let exact = Q * A / E;
    assert!(
        (u - exact).abs() < 1e-9 * exact,
        "membrane stretch {u}, exact {exact}"
    );
    Ok(())
}

/// The drilling degree of freedom must remove the singularity **without**
/// resisting a rigid rotation of the facet about its own normal — which costs no
/// energy. Tying it to the membrane rotation is what achieves both; a diagonal
/// penalty, the tempting shortcut, would fail this.
#[test]
fn a_rigid_drilling_rotation_costs_no_energy() -> Result<()> {
    for formulation in [ShellFormulation::Thick, ShellFormulation::Kirchhoff] {
        rigid_drilling(formulation)?;
    }
    Ok(())
}

fn rigid_drilling(formulation: ShellFormulation) -> Result<()> {
    let h = 0.02;
    let (grid, fes, _coords, n) = plate(2, ElementType::QUA4)?;
    let model = model::shell(&fes, formulation, MaterialSymmetry::Isotropic)?;
    let materials =
        pyrucast::ops::element_field::material_field(&model, &[("E", E), ("nu", NU), ("h", h)])?;
    let k = pyrucast::ops::matrix::stiffness(&model, &materials)?;

    // A rigid rotation of the whole plate about z: u = (−y, x, 0), θ_z = 1.
    let sm = Handle::new(SubMesh::poi1_from_nodes(&grid)?);
    let mut field = SubNodeField::from_poi1(&sm, comps_of())?;
    for node in &grid {
        let p = node.position()?;
        field.set_value(node.id(), "u_x", -p[1])?;
        field.set_value(node.id(), "u_y", p[0])?;
        field.set_value(node.id(), "r_z", 1.0)?;
    }
    let u = NodeField::from_sub(field);

    // The strain energy uᵀKu must vanish: a rigid motion is in the kernel.
    let energy = energy_of(&k, &u, &grid)?;
    // The comparison that means something: a **spurious** drilling field — the
    // same θ_z with no membrane displacement under it — must cost real energy,
    // which is what removes the singularity. The rigid motion costs none.
    let mut spurious = SubNodeField::from_poi1(&sm, comps_of())?;
    for node in &grid {
        spurious.set_value(node.id(), "r_z", 1.0)?;
    }
    let spurious = NodeField::from_sub(spurious);
    let stiff = energy_of(&k, &spurious, &grid)?;
    let _ = n;
    assert!(
        stiff > 0.0,
        "the drilling DOF must be restrained (got {stiff})"
    );
    assert!(
        energy.abs() < 1e-9 * stiff,
        "a rigid drilling rotation must cost no energy: {energy} against {stiff}"
    );
    Ok(())
}

/// A rigid **tilt** of the whole plate — `w = x` with the rotation that goes
/// with it — must cost no energy either. Assembled, this checks what the element
/// tables cannot: the sign convention tying the deflection to the rotation, and
/// the local→global rotation that carries it.
///
/// Kirchhoff reads `β = −∇w`, and the shell's rotation is `β_x = θ_y`, so the
/// tilt is `u_z = x` with `r_y = −1`. A formulation that got that sign backwards
/// would double the rotation instead of cancelling it, and would resist a motion
/// that bends nothing.
#[test]
fn a_rigid_tilt_of_the_plate_costs_no_energy() -> Result<()> {
    let h = 0.02;
    for formulation in [ShellFormulation::Thick, ShellFormulation::Kirchhoff] {
        for element in [ElementType::QUA4, ElementType::TRI3] {
            let (grid, fes, _coords, _) = plate(2, element)?;
            let model = model::shell(&fes, formulation, MaterialSymmetry::Isotropic)?;
            let materials = pyrucast::ops::element_field::material_field(
                &model,
                &[("E", E), ("nu", NU), ("h", h)],
            )?;
            let k = pyrucast::ops::matrix::stiffness(&model, &materials)?;

            let sm = Handle::new(SubMesh::poi1_from_nodes(&grid)?);
            let mut field = SubNodeField::from_poi1(&sm, comps_of())?;
            for node in &grid {
                field.set_value(node.id(), "u_z", node.position()?[0])?;
                field.set_value(node.id(), "r_y", -1.0)?;
            }
            let tilt = NodeField::from_sub(field);
            let energy = energy_of(&k, &tilt, &grid)?;

            // The scale to judge « zero » against: the same rotation with a flat
            // plate under it, which really does bend.
            let mut bent = SubNodeField::from_poi1(&sm, comps_of())?;
            for node in &grid {
                bent.set_value(node.id(), "r_y", -1.0)?;
            }
            let scale = energy_of(&k, &NodeField::from_sub(bent), &grid)?;
            assert!(
                scale > 0.0,
                "{formulation} {element:?}: nothing to compare to"
            );
            assert!(
                energy.abs() < 1e-9 * scale,
                "{formulation} {element:?}: a rigid tilt must cost no energy: \
                 {energy} against {scale}"
            );
        }
    }
    Ok(())
}

/// The mass of one triangle of area `A_t`: on each translation, the consistent
/// `ρhA_t/12·[[2,1,1],[1,2,1],[1,1,2]]`; on the rotations, nothing. Read through
/// `uᵀMu` on three fields: one node moving (`2/12`), two nodes moving together
/// (`(2+2+1+1)/12`), and every rotation at once (zero).
#[test]
fn a_triangle_has_the_consistent_mass_of_its_translations() -> Result<()> {
    let (rho, h) = (7800.0, 0.01);
    let coords = Handle::new(Coords::new(3)?);
    let nodes: Vec<Node> = [[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.5, 1.5, 0.0]]
        .iter()
        .map(|p| Node::create_in(coords.clone(), p))
        .collect::<Result<_>>()?;
    let area = 0.5 * 2.0 * 1.5;
    let mut sm = SubMesh::new(coords.clone(), ElementType::TRI3);
    sm.add_cell(&nodes.iter().map(Node::id).collect::<Vec<_>>())?;
    let fes = FiniteElementSpace::lagrange1(&Mesh::from_submesh(sm))?;
    for formulation in [ShellFormulation::Thick, ShellFormulation::Kirchhoff] {
        let model = model::shell(&fes, formulation, MaterialSymmetry::Isotropic)?;
        let materials = pyrucast::ops::element_field::material_field(
            &model,
            &[("E", E), ("nu", NU), ("h", h), ("rho", rho)],
        )?;
        let m = pyrucast::ops::matrix::mass(&model, &materials)?;
        let mass = rho * h * area;
        let sm = Handle::new(SubMesh::poi1_from_nodes(&nodes)?);
        let kinetic = |moving: &[(usize, &str)]| -> Result<f64> {
            let mut field = SubNodeField::from_poi1(&sm, comps_of())?;
            for &(k, var) in moving {
                field.set_value(nodes[k].id(), var, 1.0)?;
            }
            let u = NodeField::from_sub(field);
            let mu = m.mul_field(&u)?;
            let mut e = 0.0;
            for node in &nodes {
                for (var, dual) in [("u_x", "f_x"), ("u_y", "f_y"), ("u_z", "f_z")] {
                    e += u.value(node.id(), var)? * mu.value(node.id(), dual)?;
                }
            }
            Ok(e)
        };
        let one = kinetic(&[(0, "u_z")])?;
        let two = kinetic(&[(0, "u_x"), (1, "u_x")])?;
        let rotations: Vec<(usize, &str)> = (0..3)
            .flat_map(|k| ["r_x", "r_y", "r_z"].map(|r| (k, r)))
            .collect();
        let spun = kinetic(&rotations)?;
        assert!(
            (one - mass * 2.0 / 12.0).abs() < 1e-12 * mass,
            "{formulation}: one node, {one} against {}",
            mass * 2.0 / 12.0
        );
        assert!(
            (two - mass * 6.0 / 12.0).abs() < 1e-12 * mass,
            "{formulation}: two nodes, {two} against {}",
            mass * 6.0 / 12.0
        );
        assert_eq!(spun, 0.0, "{formulation}: the rotations carry no mass");
    }
    Ok(())
}

/// Spruce, the wood of a soundboard: the fibre is the material axis 1.
const SPRUCE: [(&str, f64); 4] = [
    ("E_1", 6.322e9),
    ("E_2", 0.78e9),
    ("nu_12", 0.59),
    ("G_12", 0.854e9),
];
const SPRUCE_RHO: f64 = 444.0;

/// The `count` lowest frequencies of a simply supported orthotropic plate
/// `a × b` of thickness `h`, its fibre along `y`, by Navier's series — exact
/// for a thin plate: `ω²_mn = π⁴/(ρh)·[D_xx(m/a)⁴ + 2(D_12 + 2D_66)(m/a)²(n/b)²
/// + D_yy(n/b)⁴]`, with `D_xx` across the fibre and `D_yy` along it.
fn navier(a: f64, b: f64, h: f64, count: usize) -> Vec<f64> {
    let [(_, e1), (_, e2), (_, nu12), (_, g12)] = SPRUCE;
    let delta = 1.0 - nu12 * nu12 * e2 / e1;
    let c = h * h * h / 12.0;
    let (d_along, d_across) = (e1 * c / delta, e2 * c / delta);
    let (d12, d66) = (nu12 * e2 * c / delta, g12 * c);
    let pi4 = std::f64::consts::PI.powi(4);
    let mut f: Vec<f64> = (1..=6)
        .flat_map(|m| (1..=6).map(move |n| (m as f64 / a, n as f64 / b)))
        .map(|(p, q)| {
            let w2 = pi4 / (SPRUCE_RHO * h)
                * (d_across * p.powi(4)
                    + 2.0 * (d12 + 2.0 * d66) * p * p * q * q
                    + d_along * q.powi(4));
            w2.sqrt() / (2.0 * std::f64::consts::PI)
        })
        .collect();
    f.sort_by(f64::total_cmp);
    f.truncate(count);
    f
}

/// The supported plate of [`navier`]: 0.2 × 0.4 m, 2 mm thick.
const PLATE: (f64, f64, f64) = (0.2, 0.4, 0.002);

/// The `count` lowest frequencies of the plate of [`PLATE`] in shells of edge
/// `size`, `u = 0` on its edge (the rotations free), the fibre given as
/// `V1 = (0, 1, 0)` and projected on each facet. In TRI3, the rectangle is
/// triangulated, and the facets' local axes follow first edges of every
/// direction; in QUA4, it is a grid.
fn supported_plate(
    formulation: ShellFormulation,
    element: ElementType,
    size: f64,
    count: usize,
) -> Result<Vec<f64>> {
    let (a, b, h) = PLATE;
    let coords = Handle::new(Coords::new(3)?);
    let (nx, ny) = ((a / size).round() as usize, (b / size).round() as usize);
    let (dx, dy) = (a / nx as f64, b / ny as f64);
    let plate = if element == ElementType::TRI3 {
        let mut ring = Vec::new();
        ring.extend((0..nx).map(|i| [i as f64 * dx, 0.0, 0.0]));
        ring.extend((0..ny).map(|j| [a, j as f64 * dy, 0.0]));
        ring.extend((0..nx).map(|i| [a - i as f64 * dx, b, 0.0]));
        ring.extend((0..ny).map(|j| [0.0, b - j as f64 * dy, 0.0]));
        let ring: Vec<Node> = ring
            .iter()
            .map(|p| Node::create_in(coords.clone(), p))
            .collect::<Result<_>>()?;
        let mut contour = Mesh::from_submesh(SubMesh::new(coords.clone(), ElementType::SEG2));
        for k in 0..ring.len() {
            contour.add_cell(&[ring[k].id(), ring[(k + 1) % ring.len()].id()])?;
        }
        pyrucast::ops::mesh::triangulate_surface(&contour, ElementType::TRI3, Some(size))?
    } else {
        let grid: Vec<Node> = (0..=ny)
            .flat_map(|j| (0..=nx).map(move |i| [i as f64 * dx, j as f64 * dy, 0.0]))
            .map(|p| Node::create_in(coords.clone(), &p))
            .collect::<Result<_>>()?;
        let at = |i: usize, j: usize| grid[j * (nx + 1) + i].id();
        let mut mesh = Mesh::from_submesh(SubMesh::new(coords.clone(), ElementType::QUA4));
        for j in 0..ny {
            for i in 0..nx {
                mesh.add_cell(&[at(i, j), at(i + 1, j), at(i + 1, j + 1), at(i, j + 1)])?;
            }
        }
        mesh
    };
    let edge = pyrucast::ops::mesh::border(&plate, None)?;
    let fes = FiniteElementSpace::lagrange1(&plate)?;
    let shell = model::shell(&fes, formulation, MaterialSymmetry::Orthotropic)?;
    let mut supported =
        shell.union(&model::dirichlet(&edge, &shell, "u_x", Default::default())?)?;
    for var in ["u_y", "u_z"] {
        supported = supported.union(&model::dirichlet(&edge, &shell, var, Default::default())?)?;
    }
    let mut pairs = SPRUCE.to_vec();
    // Transverse shear moduli of their own, two different ones, so that the
    // rotation of the shear block is exercised.
    pairs.extend([("G_13", 0.854e9), ("G_23", 0.427e9)]);
    pairs.extend([
        ("h", h),
        ("rho", SPRUCE_RHO),
        ("V1X", 0.0),
        ("V1Y", 1.0),
        ("V1Z", 0.0),
    ]);
    let materials = pyrucast::ops::element_field::material_field(&supported, &pairs)?;
    let k = pyrucast::ops::matrix::stiffness(&supported, &materials)?;
    let m = pyrucast::ops::matrix::mass(&shell, &materials)?;
    let modes = pyrucast::ops::solver::eigen(
        &k,
        &m,
        count,
        0.0,
        pyrucast::ops::solver::Normalization::Mass,
    )?;
    Ok(modes
        .iter()
        .map(|mode| mode.eigenvalue.sqrt() / (2.0 * std::f64::consts::PI))
        .collect())
}

/// A simply supported spruce plate, its fibre along `y`, against Navier's
/// series, at an edge of 2 cm. Discrete Kirchhoff on a triangulated rectangle
/// — local axes in every direction — converges to it at order 2: the largest
/// gap is 1.53 % at 2 cm, 0.39 % at 1 cm, 0.10 % at 5 mm. The thick quadrangle
/// carries the transverse shear too: 4.07 % at 2 cm, 0.79 % at 1 cm, then just
/// below the thin theory at 5 mm (−0.37 % to +0.01 %), as the isotropic element
/// is. A factor 2 on `G_12` would move the first mode by some 17 %.
#[test]
fn an_orthotropic_supported_plate_matches_navier() -> Result<()> {
    let (a, b, h) = PLATE;
    let exact = navier(a, b, h, 5);
    for (formulation, element, tolerance) in [
        (ShellFormulation::Kirchhoff, ElementType::TRI3, 0.02),
        (ShellFormulation::Thick, ElementType::QUA4, 0.05),
    ] {
        let f = supported_plate(formulation, element, 0.02, 5)?;
        for (k, (got, want)) in f.iter().zip(&exact).enumerate() {
            assert!(
                (got - want).abs() < tolerance * want,
                "{formulation} {element:?}: mode {k} at {got} Hz, Navier {want} Hz"
            );
        }
    }
    Ok(())
}

/// An orthotropic section whose constants are isotropic — `E_1 = E_2 = E`,
/// every `G = E/2(1+ν)` — is the isotropic section, whatever its fibre: on an
/// oblique triangle, the two stiffness matrices agree to rounding, in both
/// formulations. A convergence tolerance would let a factor on `G_12` hide;
/// this cannot.
#[test]
fn a_degenerate_orthotropic_section_is_the_isotropic_one() -> Result<()> {
    let coords = Handle::new(Coords::new(3)?);
    let nodes: Vec<Node> = [[0.0, 0.0, 0.0], [1.0, 0.2, 0.3], [0.3, 0.9, -0.2]]
        .iter()
        .map(|p| Node::create_in(coords.clone(), p))
        .collect::<Result<_>>()?;
    let mut sm = SubMesh::new(coords.clone(), ElementType::TRI3);
    sm.add_cell(&nodes.iter().map(Node::id).collect::<Vec<_>>())?;
    let fes = FiniteElementSpace::lagrange1(&Mesh::from_submesh(sm))?;
    let (h, g) = (0.01, E / (2.0 * (1.0 + NU)));
    for formulation in [ShellFormulation::Thick, ShellFormulation::Kirchhoff] {
        let iso = model::shell(&fes, formulation, MaterialSymmetry::Isotropic)?;
        let ortho = model::shell(&fes, formulation, MaterialSymmetry::Orthotropic)?;
        let iso_mat =
            pyrucast::ops::element_field::material_field(&iso, &[("E", E), ("nu", NU), ("h", h)])?;
        let ortho_mat = pyrucast::ops::element_field::material_field(
            &ortho,
            &[
                ("E_1", E),
                ("E_2", E),
                ("nu_12", NU),
                ("G_12", g),
                ("G_13", g),
                ("G_23", g),
                ("h", h),
                ("V1X", 0.3),
                ("V1Y", 0.8),
                ("V1Z", 0.1),
            ],
        )?;
        let k_iso = pyrucast::ops::matrix::stiffness(&iso, &iso_mat)?.to_dmatrix()?;
        let k_ortho = pyrucast::ops::matrix::stiffness(&ortho, &ortho_mat)?.to_dmatrix()?;
        let gap = (&k_ortho - &k_iso).amax();
        assert!(
            gap <= 1e-12 * k_iso.amax(),
            "{formulation}: the degenerate orthotropic section differs by {gap:e} (scale {:e})",
            k_iso.amax()
        );
    }
    Ok(())
}

// ─── Fixtures ───────────────────────────────────────────────────────────────

/// The six shell DOF names.
fn comps_of() -> Vec<String> {
    ["u_x", "u_y", "u_z", "r_x", "r_y", "r_z"]
        .iter()
        .map(|s| s.to_string())
        .collect()
}

/// The strain energy `uᵀKu` of a nodal field.
fn energy_of(
    k: &pyrucast::containers::matrix::Matrix,
    u: &NodeField,
    grid: &[Node],
) -> Result<f64> {
    let ku = k.mul_field(u)?;
    let mut energy = 0.0;
    for node in grid {
        for (var, dual) in [
            ("u_x", "f_x"),
            ("u_y", "f_y"),
            ("u_z", "f_z"),
            ("r_x", "m_x"),
            ("r_y", "m_y"),
            ("r_z", "m_z"),
        ] {
            energy += u.value(node.id(), var)? * ku.value(node.id(), dual)?;
        }
    }
    Ok(energy)
}

/// An `n×n` plate on `[0, A]²`, flat in the `z = 0` plane of a 3-D space, in
/// QUA4 facets or in TRI3 ones (each cell cut along the same diagonal).
#[allow(clippy::type_complexity)]
fn plate(
    n: usize,
    element: ElementType,
) -> Result<(
    Vec<Node>,
    FiniteElementSpace,
    pyrucast::handle::Handle<Coords>,
    usize,
)> {
    let coords = Handle::new(Coords::new(3)?);
    let step = A / n as f64;
    let mut grid = Vec::new();
    for j in 0..=n {
        for i in 0..=n {
            grid.push(Node::create_in(
                coords.clone(),
                &[i as f64 * step, j as f64 * step, 0.0],
            )?);
        }
    }
    let idx = |i: usize, j: usize| j * (n + 1) + i;
    let mut mesh = Mesh::from_submesh(SubMesh::new(coords.clone(), element));
    for j in 0..n {
        for i in 0..n {
            let (a, b, c, d) = (
                grid[idx(i, j)].id(),
                grid[idx(i + 1, j)].id(),
                grid[idx(i + 1, j + 1)].id(),
                grid[idx(i, j + 1)].id(),
            );
            match element {
                ElementType::QUA4 => {
                    mesh.add_cell(&[a, b, c, d])?;
                }
                _ => {
                    mesh.add_cell(&[a, b, c])?;
                    mesh.add_cell(&[a, c, d])?;
                }
            }
        }
    }
    let fes = FiniteElementSpace::lagrange1(&mesh)?;
    Ok((grid, fes, coords, n))
}

/// Homogeneous Dirichlet `var = 0` on every node of `nodes`.
fn clamp(target: &Model, nodes: &[Node], var: &str) -> Result<Model> {
    let imposed = Mesh::from_submesh(SubMesh::poi1_from_nodes(nodes)?);
    model::dirichlet(&imposed, target, var, Default::default())
}

/// The central deflection of a clamped square plate under a uniform pressure,
/// on an `n×n` mesh of thickness `h`.
fn central_deflection(
    n: usize,
    h: f64,
    formulation: ShellFormulation,
    element: ElementType,
) -> Result<f64> {
    let (grid, fes, coords, _) = plate(n, element)?;
    let idx = |i: usize, j: usize| j * (n + 1) + i;

    let mut model = model::shell(&fes, formulation, MaterialSymmetry::Isotropic)?;
    // Clamped all round: every DOF held on the boundary.
    let mut boundary = Vec::new();
    for j in 0..=n {
        for i in 0..=n {
            if i == 0 || i == n || j == 0 || j == n {
                boundary.push(grid[idx(i, j)].clone());
            }
        }
    }
    for var in ["u_x", "u_y", "u_z", "r_x", "r_y", "r_z"] {
        model = model.union(&clamp(&model, &boundary, var)?)?;
    }
    // The in-plane DOFs and the drilling one play no part in pure bending, and a
    // flat plate leaves them unrestrained; hold them on the **interior** nodes so
    // the system is regular. Only the interior — the boundary already holds them,
    // and imposing a DOF twice gives two multipliers for one condition, which is
    // singular by construction.
    let interior: Vec<Node> = (0..=n)
        .flat_map(|j| (0..=n).map(move |i| (i, j)))
        .filter(|&(i, j)| i != 0 && i != n && j != 0 && j != n)
        .map(|(i, j)| grid[idx(i, j)].clone())
        .collect();
    if !interior.is_empty() {
        for var in ["u_x", "u_y", "r_z"] {
            model = model.union(&clamp(&model, &interior, var)?)?;
        }
    }
    // The uniform pressure, as consistent nodal loads on the surface itself.
    model = model.union(&model::flux(&fes, &model, "f_z")?)?;

    let materials = pyrucast::ops::element_field::material_field(
        &model,
        &[("E", E), ("nu", NU), ("h", h), ("phi_f_z", Q)],
    )?;
    let load = pyrucast::ops::node_field::external_forces(&model, &materials)?;
    let _ = coords;

    let k = pyrucast::ops::matrix::stiffness(&model, &materials)?;
    let solution = solve(&k, &load)?;
    // The centre of an even mesh is a node.
    solution.value(grid[idx(n / 2, n / 2)].id(), "u_z")
}
