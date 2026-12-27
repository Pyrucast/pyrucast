//! A distributed load on a beam, against its closed forms.
//!
//! The consistent forces of a uniform density `q` on a member `d`, of length
//! `L`, do not depend on the axes: `qL/2` at each end, and the moments
//! `±(L/12)·d × q` — the `±qL²/12` of the textbooks. A couple `m` along the
//! member does see the shear, through `Φ`: forces `±m/(1+Φ)` across the member,
//! and moments `mL/2 · Φ/(1+Φ)`. Both are written here as vectors, in the
//! global axes: nothing is shared with the shape functions, the local axes or
//! the sign of the two bending planes of the kernel.

use pyrucast::aggregate::Aggregate;
use pyrucast::archive::{self, ArchiveRoot};
use pyrucast::atoms::{ElementType, Interpolation, Node, QuadratureRule};
use pyrucast::containers::finite_element_space::FiniteElementSpace;
use pyrucast::containers::mesh::{Mesh, SubMesh};
use pyrucast::containers::model::Model;
use pyrucast::containers::node_field::NodeField;
use pyrucast::coords::Coords;
use pyrucast::handle::Handle;
use pyrucast::models::beam::BeamModel;
use pyrucast::ops::element_field::material_field;
use pyrucast::ops::model;
use pyrucast::ops::node_field::external_forces;
use pyrucast::ops::solver::solve;
use pyrucast::Result;

mod common;

const E: f64 = 3.0;
const G: f64 = 5.0;

fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

/// The first `dim` coordinates of a point.
fn node(coords: &Handle<Coords>, x: [f64; 3], dim: usize) -> Result<Node> {
    Node::create_in(coords.clone(), &x[..dim])
}

/// The beam of either theory on `mesh`, with its space.
fn beam(mesh: &Mesh, shear: bool) -> Result<(FiniteElementSpace, Model)> {
    if shear {
        let fes = FiniteElementSpace::new(mesh, Interpolation::ModelEmbedded)?;
        let model = model::timoshenko(&fes)?;
        Ok((fes, model))
    } else {
        let fes = FiniteElementSpace::new(mesh, Interpolation::Hermite3)?;
        let model = model::bernoulli(&fes)?;
        Ok((fes, model))
    }
}

/// The forces at the two ends, `[A, B]`, in the order of `BeamModel::dual`, of
/// one cell from the origin to `d` under the unit density `dual`.
fn unit_load(
    d: [f64; 3],
    dim: usize,
    shear: bool,
    dual: &str,
    section: &[(&str, f64)],
) -> Result<[Vec<f64>; 2]> {
    let coords = Handle::new(Coords::new(u8::try_from(dim).unwrap())?);
    let a = node(&coords, [0.0; 3], dim)?;
    let b = node(&coords, d, dim)?;
    let mut mesh = Mesh::from_submesh(SubMesh::new(coords, ElementType::SEG2));
    mesh.add_cell(&[a.id(), b.id()])?;
    let (fes, beams) = beam(&mesh, shear)?;
    let load = model::flux(&fes, &beams, dual)?;
    let density = format!("phi_{dual}");
    let values = [section, &[("E", E), ("G", G), (density.as_str(), 1.0)]].concat();
    let f = external_forces(&load, &material_field(&load, &values)?)?;
    let at = |n: &Node| -> Result<Vec<f64>> {
        BeamModel::from_space_dim(dim)?
            .dual()
            .iter()
            .map(|row| f.value(n.id(), row))
            .collect()
    };
    Ok([at(&a)?, at(&b)?])
}

fn assert_close(got: &[f64], want: &[f64], what: &str) {
    assert_eq!(got.len(), want.len());
    for (k, (g, w)) in got.iter().zip(want).enumerate() {
        assert!(
            (g - w).abs() < 1e-12,
            "{what}, entry {k}: {got:?} vs {want:?}"
        );
    }
}

/// The section of a member whose two bending planes are alike.
const SECTION: [(&str, f64); 6] = [
    ("I", 2.0),
    ("A_s", 0.7),
    ("I_y", 2.0),
    ("I_z", 2.0),
    ("A_sy", 0.7),
    ("A_sz", 0.7),
];

/// Every direction of the load, on an oblique member, in the plane and in
/// space, with and without shear: `qL/2` and `±(L/12)·d × q`.
#[test]
fn a_uniform_force_gives_its_moments_in_any_direction() -> Result<()> {
    for (dim, d) in [(2, [1.2, 1.6, 0.0]), (3, [1.0, 2.0, -2.0])] {
        let l = d.iter().map(|x| x * x).sum::<f64>().sqrt();
        for (k, dual) in ["f_x", "f_y", "f_z"][..dim].iter().enumerate() {
            let mut q = [0.0; 3];
            q[k] = 1.0;
            let moment = cross(d, q).map(|m| m * l / 12.0);
            let end = |sign: f64| -> Vec<f64> {
                let force = q[..dim].iter().map(|q| q * l / 2.0);
                let rotations = if dim == 2 { 2..3 } else { 0..3 };
                force
                    .chain(moment[rotations].iter().map(|m| sign * m))
                    .collect()
            };
            for shear in [false, true] {
                let [a, b] = unit_load(d, dim, shear, dual, &SECTION)?;
                let what = format!("{dim}-D, {dual}, shear {shear}");
                assert_close(&a, &end(1.0), &what);
                assert_close(&b, &end(-1.0), &what);
            }
        }
    }
    Ok(())
}

/// A uniform couple on an oblique member: what shows `Φ`, which a uniform force
/// hides. Its part along the member is a torsion, shared evenly.
#[test]
fn a_uniform_couple_depends_on_the_shear() -> Result<()> {
    let (d, l) = ([1.0, 2.0, -2.0], 3.0);
    let axis = d.map(|x| x / l);
    for shear in [false, true] {
        let phi = if shear {
            12.0 * E * 2.0 / (G * 0.7 * l * l)
        } else {
            0.0
        };
        for (k, dual) in ["m_x", "m_y", "m_z"].iter().enumerate() {
            let mut m = [0.0; 3];
            m[k] = 1.0;
            let force = cross(m, axis).map(|f| f / (1.0 + phi));
            let moment: Vec<f64> = (0..3)
                .map(|j| {
                    let along = axis[k] * axis[j];
                    l / 2.0 * (along + (m[j] - along) * phi / (1.0 + phi))
                })
                .collect();
            let end = |sign: f64| -> Vec<f64> {
                let force = force.iter().map(|f| sign * f);
                force.chain(moment.iter().copied()).collect()
            };
            let [a, b] = unit_load(d, 3, shear, dual, &SECTION)?;
            assert_close(&a, &end(-1.0), dual);
            assert_close(&b, &end(1.0), dual);
        }
    }
    Ok(())
}

/// Each bending plane takes its own inertia and its own shear area: along `x`,
/// a couple `m_z` reads `I_z` and `A_sy`, a couple `m_y` reads `I_y` and `A_sz`.
#[test]
fn each_bending_plane_reads_its_own_section() -> Result<()> {
    let l = 2.0;
    let section = [("I_y", 1.0), ("I_z", 3.0), ("A_sy", 0.9), ("A_sz", 0.4)];
    for (dual, row, i, a_s) in [("m_z", 5, 3.0, 0.9), ("m_y", 4, 1.0, 0.4)] {
        let phi = 12.0 * E * i / (G * a_s * l * l);
        let [a, _] = unit_load([l, 0.0, 0.0], 3, true, dual, &section)?;
        let want = l / 2.0 * phi / (1.0 + phi);
        assert!(
            (a[row] - want).abs() < 1e-12,
            "{dual}: {} vs {want}",
            a[row]
        );
    }
    Ok(())
}

/// A pressure acts along the normal `(t_y, −t_x)` of the member, and loads the
/// moments as the same force given by its components.
#[test]
fn a_pressure_is_a_force_along_the_normal() -> Result<()> {
    let (d, l) = ([1.2, 1.6, 0.0], 2.0);
    let (nx, ny) = (d[1] / l, -d[0] / l);
    // `d × n = −L` along z.
    let moment = -l * l / 12.0;
    let [a, b] = unit_load(d, 2, true, "n", &SECTION)?;
    assert_close(&a, &[nx * l / 2.0, ny * l / 2.0, moment], "A");
    assert_close(&b, &[nx * l / 2.0, ny * l / 2.0, -moment], "B");
    // In pure bending the mesh fills its space: it has no normal.
    assert!(unit_load([l, 0.0, 0.0], 1, false, "n", &SECTION).is_err());
    Ok(())
}

/// One Gauss point would give the moments `qL²/8`: the reduced rule is refused
/// for the load of either theory, and a full one on the same mesh loads a beam
/// that has it.
#[test]
fn a_reduced_quadrature_is_refused() -> Result<()> {
    let coords = Handle::new(Coords::new(2)?);
    let a = node(&coords, [0.0; 3], 2)?;
    let b = node(&coords, [2.0, 0.0, 0.0], 2)?;
    let mut mesh = Mesh::from_submesh(SubMesh::new(coords, ElementType::SEG2));
    mesh.add_cell(&[a.id(), b.id()])?;
    for (interpolation, theory) in [
        (Interpolation::Hermite3, model::bernoulli as fn(&_) -> _),
        (Interpolation::ModelEmbedded, model::timoshenko),
    ] {
        let reduced =
            FiniteElementSpace::with_choices(&mesh, &[(interpolation, QuadratureRule::Reduced)])?;
        let beams: Model = theory(&reduced)?;
        let Err(err) = model::flux(&reduced, &beams, "f_y") else {
            panic!("a load accepted a reduced {interpolation} space");
        };
        assert!(err.to_string().contains("REDUCED"), "{err}");
        let full = FiniteElementSpace::new(&mesh, interpolation)?;
        assert!(model::flux(&full, &beams, "f_y").is_ok());
    }
    Ok(())
}

/// A cantilever in pure bending, one element: its tip deflects by the exact
/// `qL⁴/8EI`, plus `qL²/2GA_s` with shear, and turns by `qL³/6EI`.
#[test]
fn one_element_gives_the_exact_tip_of_a_cantilever() -> Result<()> {
    let (l, q, i, a_s) = (2.0, 0.3, 4.0, 0.6);
    let coords = Handle::new(Coords::new(1)?);
    let a = node(&coords, [0.0; 3], 1)?;
    let b = node(&coords, [l, 0.0, 0.0], 1)?;
    let mut mesh = Mesh::from_submesh(SubMesh::new(coords, ElementType::SEG2));
    mesh.add_cell(&[a.id(), b.id()])?;
    for shear in [false, true] {
        let (fes, beams) = beam(&mesh, shear)?;
        let mut whole = beams.union(&model::flux(&fes, &beams, "f_w")?)?;
        for var in ["w", "theta"] {
            let held = Mesh::from_submesh(SubMesh::poi1_from_nodes(std::slice::from_ref(&a))?);
            whole = whole.union(&model::dirichlet(&held, &beams, var, Default::default())?)?;
        }
        let materials = material_field(
            &whole,
            &[("E", E), ("I", i), ("G", G), ("A_s", a_s), ("phi_f_w", q)],
        )?;
        let k = pyrucast::ops::matrix::stiffness(&whole, &materials)?;
        let u: NodeField = solve(&k, &external_forces(&whole, &materials)?)?;
        let bending = q * l.powi(4) / (8.0 * E * i);
        let sheared = if shear {
            q * l * l / (2.0 * G * a_s)
        } else {
            0.0
        };
        assert!((u.value(b.id(), "w")? - bending - sheared).abs() < 1e-12);
        assert!((u.value(b.id(), "theta")? - q * l.powi(3) / (6.0 * E * i)).abs() < 1e-12);
    }
    Ok(())
}

/// A load on its own space covers a part of the beams, and comes back from an
/// archive as it was.
#[test]
fn a_load_covers_a_part_of_the_beams() -> Result<()> {
    let coords = Handle::new(Coords::new(2)?);
    let n: Vec<Node> = [0.0, 1.0, 3.0]
        .iter()
        .map(|x| node(&coords, [*x, 0.0, 0.0], 2))
        .collect::<Result<_>>()?;
    let line = |cells: &[[usize; 2]]| -> Result<Mesh> {
        let mut mesh = Mesh::from_submesh(SubMesh::new(coords.clone(), ElementType::SEG2));
        for [i, j] in cells {
            mesh.add_cell(&[n[*i].id(), n[*j].id()])?;
        }
        Ok(mesh)
    };
    let (_, beams) = beam(&line(&[[0, 1], [1, 2]])?, true)?;
    let part = FiniteElementSpace::new(&line(&[[1, 2]])?, Interpolation::ModelEmbedded)?;
    let whole = beams.union(&model::flux(&part, &beams, "f_y")?)?;

    let dir = common::TempDir::new("pyrucast_beam_flux");
    let path = dir.join("model.pyr");
    archive::save(&path, &[("model", &whole as &dyn ArchiveRoot)])?;
    let reloaded = archive::load(&path)?.model("model")?;

    for m in [&whole, &reloaded] {
        let mut values = SECTION.to_vec();
        values.extend([("E", E), ("G", G), ("A", 1.0), ("phi_f_y", 1.0)]);
        let f = external_forces(m, &material_field(m, &values)?)?;
        // The loaded cell has length 2; the first node is not on it.
        assert!(f.value(n[0].id(), "f_y").map_or(true, |v| v == 0.0));
        assert!((f.value(n[1].id(), "f_y")? - 1.0).abs() < 1e-12);
        assert!((f.value(n[1].id(), "m_z")? - 1.0 / 3.0).abs() < 1e-12);
        assert!((f.value(n[2].id(), "m_z")? + 1.0 / 3.0).abs() < 1e-12);
    }
    Ok(())
}
