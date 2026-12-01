//! The acoustic fluid, on what its matrices must get right.
//!
//! **The kernels.** On one prism of volume `V`, the stiffness is `Q₀/(ρc²)` on
//! the pressure, so a uniform pressure loads it by `V/(ρc²)` in all; the mass
//! couples `p` and `φ` through `Q₀/c²` (`V/c²` in all) and holds `−ρH` on
//! `φ`, whose rows sum to zero: a uniform potential moves no fluid.

use pyrucast::atoms::{ElementType, Node};
use pyrucast::containers::finite_element_space::FiniteElementSpace;
use pyrucast::containers::matrix::Matrix;
use pyrucast::containers::mesh::{Mesh, SubMesh};
use pyrucast::containers::node_field::{NodeField, SubNodeField};
use pyrucast::coords::Coords;
use pyrucast::handle::Handle;
use pyrucast::ops::model;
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
