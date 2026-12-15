//! Degenerate beam inputs, refused through the public API.
//!
//! A cell of zero length divides by its own length in every beam kernel — the
//! stiffness, the mass, the deformation operator — so each of them must answer
//! with the same error rather than with `NaN`. A non-positive shear stiffness
//! `G·A_s` is refused where the material is read: `Φ = 12EI/(G·A_s·L²)` would
//! blow up, and reading a zero area as « no shear » would give the *opposite*
//! physics — an absent `A_s` is the only way to say « no shear ».

use pyrucast::atoms::{ElementType, Interpolation, Node};
use pyrucast::containers::finite_element_space::FiniteElementSpace;
use pyrucast::containers::mesh::{Mesh, SubMesh};
use pyrucast::containers::model::Model;
use pyrucast::containers::node_field::{NodeField, SubNodeField};
use pyrucast::coords::Coords;
use pyrucast::handle::Handle;
use pyrucast::ops::element_field::{beam_deformation, material_field};
use pyrucast::ops::{matrix, model};
use pyrucast::Result;

/// The DOFs each configuration reads, by mesh dimension.
fn dofs_of(dim: u8) -> Vec<&'static str> {
    match dim {
        1 => vec!["w", "theta"],
        2 => vec!["u_x", "u_y", "r_z"],
        _ => vec!["u_x", "u_y", "u_z", "r_x", "r_y", "r_z"],
    }
}

/// The Timoshenko material of each configuration, with the mass's optional
/// components (`A` in 1-D, `rho` everywhere) so that a guard elsewhere is
/// never masked by a missing component.
fn material_pairs(dim: u8, a_s: f64) -> Vec<(&'static str, f64)> {
    match dim {
        1 => vec![
            ("E", 1.0),
            ("I", 1.0),
            ("G", 1.0),
            ("A_s", a_s),
            ("A", 1.0),
            ("rho", 1.0),
        ],
        2 => vec![
            ("E", 1.0),
            ("A", 1.0),
            ("I", 1.0),
            ("G", 1.0),
            ("A_s", a_s),
            ("rho", 1.0),
        ],
        _ => vec![
            ("E", 1.0),
            ("A", 1.0),
            ("I_y", 1.0),
            ("I_z", 1.0),
            ("J", 1.0),
            ("G", 1.0),
            ("A_sy", a_s),
            ("A_sz", a_s),
            ("rho", 1.0),
        ],
    }
}

/// One `SEG2` cell from `a` to `b`, as a `MODEL_EMBEDDED` space, with the two
/// nodes handed back for the deformation's support.
fn one_cell(dim: u8, a: &[f64], b: &[f64]) -> Result<(FiniteElementSpace, Vec<Node>)> {
    let coords = Handle::new(Coords::new(dim)?);
    let nodes: Vec<Node> = [a, b]
        .iter()
        .map(|p| Node::create_in(coords.clone(), p))
        .collect::<Result<_>>()?;
    let mut mesh = Mesh::from_submesh(SubMesh::new(coords, ElementType::SEG2));
    mesh.add_cell(&[nodes[0].id(), nodes[1].id()])?;
    let fes = FiniteElementSpace::new(&mesh, Interpolation::ModelEmbedded)?;
    Ok((fes, nodes))
}

/// The deformation of a zero DOF field: only the geometry matters here.
fn deformation(
    dim: u8,
    fes: &FiniteElementSpace,
    nodes: &[Node],
    model: &Model,
    pairs: &[(&str, f64)],
) -> Result<pyrucast::containers::element_field::ElementField> {
    let support = Handle::new(SubMesh::poi1_from_nodes(nodes)?);
    let u = NodeField::from_sub(SubNodeField::from_poi1(
        &support,
        dofs_of(dim).into_iter().map(str::to_string).collect(),
    )?);
    let mat = material_field(model, pairs)?;
    beam_deformation(&u, fes, &mat)
}

/// A cell whose two nodes coincide, in each dimension.
fn coincident(dim: u8) -> (Vec<f64>, Vec<f64>) {
    let at = vec![0.0; dim as usize];
    (at.clone(), at)
}

/// Every kernel that divides by the cell's length refuses a cell of zero
/// length — the stiffness, the mass and the deformation operator, in the three
/// configurations. Before the guards, all of them answered `Ok` with `NaN`.
#[test]
fn a_zero_length_cell_is_refused_everywhere() -> Result<()> {
    for dim in 1..=3 {
        let (a, b) = coincident(dim);
        let (fes, nodes) = one_cell(dim, &a, &b)?;
        let m = model::timoshenko(&fes)?;
        let pairs = material_pairs(dim, 2.0);
        let mat = material_field(&m, &pairs)?;

        let err = matrix::stiffness(&m, &mat).unwrap_err().to_string();
        assert!(err.contains("zero length"), "{dim}-D stiffness: {err}");
        let err = matrix::mass(&m, &mat).unwrap_err().to_string();
        assert!(err.contains("zero length"), "{dim}-D mass: {err}");
        let err = deformation(dim, &fes, &nodes, &m, &pairs)
            .unwrap_err()
            .to_string();
        assert!(err.contains("zero length"), "{dim}-D deformation: {err}");
    }
    Ok(())
}

/// A non-positive shear stiffness is refused where the material is read, and
/// the error names the area: `A_s` in 1-D and 2-D, `A_sy`/`A_sz` in 3-D. A
/// zero area must not slip through as « no shear » — that is what an absent
/// `A_s` says, and the two give opposite physics.
#[test]
fn a_non_positive_shear_area_is_refused() -> Result<()> {
    for dim in 1..=3 {
        let mut b = vec![0.0; dim as usize];
        b[0] = 1.0;
        let a = vec![0.0; dim as usize];
        let (fes, nodes) = one_cell(dim, &a, &b)?;
        let m = model::timoshenko(&fes)?;
        for a_s in [0.0, -2.0] {
            let pairs = material_pairs(dim, a_s);
            let mat = material_field(&m, &pairs)?;
            let err = matrix::stiffness(&m, &mat).unwrap_err().to_string();
            assert!(
                err.contains("shear stiffness"),
                "{dim}-D stiffness, A_s = {a_s}: {err}"
            );
            let err = deformation(dim, &fes, &nodes, &m, &pairs)
                .unwrap_err()
                .to_string();
            assert!(
                err.contains("shear stiffness"),
                "{dim}-D deformation, A_s = {a_s}: {err}"
            );
        }
    }
    Ok(())
}
