//! Degenerate beam inputs, refused through the public API.
//!
//! A cell of zero length divides by its own length in every beam kernel — the
//! stiffness, the mass, the geometric stiffness, the internal forces, the
//! deformation operator — so each of them must answer with the same error
//! rather than with `NaN`. A non-positive shear stiffness `G·A_s` is refused
//! where the material is read: `Φ = 12EI/(G·A_s·L²)` would blow up, and
//! reading a zero area as « no shear » would give the *opposite* physics — an
//! absent `A_s` is the only way to say « no shear ». The error names the area
//! at fault.

use pyrucast::atoms::{ElementType, Interpolation, Node};
use pyrucast::containers::element_field::ElementField;
use pyrucast::containers::finite_element_space::FiniteElementSpace;
use pyrucast::containers::mesh::{Mesh, SubMesh};
use pyrucast::containers::model::Model;
use pyrucast::containers::node_field::{NodeField, SubNodeField};
use pyrucast::coords::Coords;
use pyrucast::handle::Handle;
use pyrucast::ops::element_field::material_field;
use pyrucast::ops::element_field::{beam_deformation, behavior};
use pyrucast::ops::{matrix, model, node_field};
use pyrucast::Result;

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

/// The 3-D material with the two shear areas set apart, so one of them alone
/// can be the non-positive one.
fn material_pairs_3d(a_sy: f64, a_sz: f64) -> Vec<(&'static str, f64)> {
    vec![
        ("E", 1.0),
        ("A", 1.0),
        ("I_y", 1.0),
        ("I_z", 1.0),
        ("J", 1.0),
        ("G", 1.0),
        ("A_sy", a_sy),
        ("A_sz", a_sz),
        ("rho", 1.0),
    ]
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

/// A zero field on the model's primal variables: the kernels below read the
/// geometry and the state, not the solution.
fn zero_solution(model: &Model, nodes: &[Node]) -> Result<NodeField> {
    let support = Handle::new(SubMesh::poi1_from_nodes(nodes)?);
    let u = SubNodeField::from_poi1(&support, model.primal_vars())?;
    Ok(NodeField::from_sub(u))
}

/// A cell whose two nodes coincide, in each dimension.
fn coincident(dim: u8) -> (Vec<f64>, Vec<f64>) {
    let at = vec![0.0; dim as usize];
    (at.clone(), at)
}

/// Every kernel that divides by the cell's length refuses a cell of zero
/// length — the stiffness, the mass, the geometric stiffness, the internal
/// forces and the deformation operator, in the three configurations. Before
/// the guards, all of them answered `Ok` with `NaN`.
#[test]
fn a_zero_length_cell_is_refused_everywhere() -> Result<()> {
    for dim in 1..=3 {
        let (a, b) = coincident(dim);
        let (fes, nodes) = one_cell(dim, &a, &b)?;
        let m = model::timoshenko(&fes)?;
        let pairs = material_pairs(dim, 2.0);
        let mat = material_field(&m, &pairs)?;
        let state = behavior::initial_state(&m, &mat)?;
        let u = zero_solution(&m, &nodes)?;

        let err = matrix::stiffness(&m, &mat).unwrap_err().to_string();
        assert!(err.contains("zero length"), "{dim}-D stiffness: {err}");
        let err = matrix::mass(&m, &mat).unwrap_err().to_string();
        assert!(err.contains("zero length"), "{dim}-D mass: {err}");
        // A pure-bending beam declares no geometric stiffness; the 2-D and
        // 3-D configurations carry one, and it divides by the length too.
        if dim > 1 {
            let err = matrix::geometric(&m, &mat, &state).unwrap_err().to_string();
            assert!(err.contains("zero length"), "{dim}-D geometric: {err}");
        }
        let err = node_field::internal_forces(&m, &state, &u, &mat)
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("zero length"),
            "{dim}-D internal forces: {err}"
        );
        let err = beam_deformation(&u, &fes, &mat).unwrap_err().to_string();
        assert!(err.contains("zero length"), "{dim}-D deformation: {err}");
    }
    Ok(())
}

/// A non-positive shear stiffness is refused where the material is read, and
/// the error names the area at fault: `A_s` in 1-D and 2-D, `A_sy` or `A_sz`
/// in 3-D — one at a time, so the name in the message is the one that matters.
/// A zero area must not slip through as « no shear »: that is what an absent
/// `A_s` says, and the two give opposite physics.
#[test]
fn a_non_positive_shear_area_is_refused() -> Result<()> {
    // 1-D and 2-D: the single area `A_s`, in the stiffness, the mass and the
    // deformation.
    for dim in [1u8, 2] {
        let (fes, nodes) = one_cell(dim, &vec![0.0; dim as usize], &{
            let mut b = vec![0.0; dim as usize];
            b[0] = 1.0;
            b
        })?;
        let m = model::timoshenko(&fes)?;
        let u = zero_solution(&m, &nodes)?;
        for a_s in [0.0, -2.0] {
            let mat = material_field(&m, &material_pairs(dim, a_s))?;
            let checks: [(&str, Option<String>); 3] = [
                (
                    "stiffness",
                    matrix::stiffness(&m, &mat).err().map(|e| e.to_string()),
                ),
                ("mass", matrix::mass(&m, &mat).err().map(|e| e.to_string())),
                (
                    "deformation",
                    beam_deformation(&u, &fes, &mat)
                        .err()
                        .map(|e| e.to_string()),
                ),
            ];
            for (where_, err) in checks {
                let err = err.unwrap();
                assert!(
                    err.contains("A_s") && err.contains("shear stiffness"),
                    "{dim}-D {where_}, A_s = {a_s}: {err}"
                );
            }
        }
    }
    // 3-D: the two areas, one non-positive at a time, each named in turn.
    let (fes, nodes) = one_cell(3, &[0.0, 0.0, 0.0], &[1.0, 0.0, 0.0])?;
    let m = model::timoshenko(&fes)?;
    let u = zero_solution(&m, &nodes)?;
    for (a_sy, a_sz, name) in [(0.0, 2.0, "A_sy"), (2.0, 0.0, "A_sz")] {
        let mat = material_field(&m, &material_pairs_3d(a_sy, a_sz))?;
        let checks: [(&str, Option<String>); 3] = [
            (
                "stiffness",
                matrix::stiffness(&m, &mat).err().map(|e| e.to_string()),
            ),
            ("mass", matrix::mass(&m, &mat).err().map(|e| e.to_string())),
            (
                "deformation",
                beam_deformation(&u, &fes, &mat)
                    .err()
                    .map(|e| e.to_string()),
            ),
        ];
        for (where_, err) in checks {
            let err = err.unwrap();
            assert!(
                err.contains(name) && err.contains("shear stiffness"),
                "3-D {where_}, {name} = non-positive: {err}"
            );
        }
    }
    Ok(())
}
