//! Consistent mass (`MASS`) and heat-capacity (`CAPA`) matrices, exercised
//! end-to-end through the public API.
//!
//! The consistent element mass of a **unit QUA4** is the classic
//! `(area/36)·[[4,2,1,2],[2,4,2,1],[1,2,4,2],[2,1,2,4]]` (with `∫N_iN_j`), which
//! gives sharp per-entry oracles; the whole-matrix sum equals `n·ρ·V` (mechanics,
//! one block per component) and `ρ·cp·V` (thermal, single DOF).
//!
//! Matrix rows are labelled by the **dual** variable (`f_x`/`f_y` for mechanics,
//! `q` for thermal), columns by the **primal** one (`u_x`/`u_y`, `T`).

use pyrucast::aggregate::Aggregate;
use pyrucast::atoms::{ElementType, Interpolation, Node};
use pyrucast::containers::element_field::{ElementField, SubElementField};
use pyrucast::containers::finite_element_space::FiniteElementSpace;
use pyrucast::containers::mesh::{Mesh, SubMesh};
use pyrucast::coords::Coords;
use pyrucast::handle::Handle;
use pyrucast::models::shell::ShellFormulation;
use pyrucast::models::symmetry::MaterialSymmetry;
use pyrucast::models::tensor::Kinematics;
use pyrucast::ops::element_field::{material_field, StrainMeasure};
use pyrucast::ops::{matrix, model};
use pyrucast::Result;

/// A single unit-square QUA4 `[0,1]²` and its four corner nodes (CCW).
fn unit_quad() -> Result<(FiniteElementSpace, [Node; 4])> {
    let coords = Handle::new(Coords::new(2)?);
    let n0 = Node::create_in(coords.clone(), &[0.0, 0.0])?;
    let n1 = Node::create_in(coords.clone(), &[1.0, 0.0])?;
    let n2 = Node::create_in(coords.clone(), &[1.0, 1.0])?;
    let n3 = Node::create_in(coords.clone(), &[0.0, 1.0])?;
    let mut mesh = Mesh::from_submesh(SubMesh::new(coords, ElementType::QUA4));
    mesh.add_cell(&[n0.id(), n1.id(), n2.id(), n3.id()])?;
    let fes = FiniteElementSpace::lagrange1(&mesh)?;
    Ok((fes, [n0, n1, n2, n3]))
}

#[test]
fn consistent_mass_of_unit_quad_matches_closed_form() -> Result<()> {
    const RHO: f64 = 2.0;
    let (fes, n) = unit_quad()?;
    let model = model::elasticity(
        &fes,
        Kinematics::PlaneStress,
        MaterialSymmetry::Isotropic,
        StrainMeasure::Linear,
    )?;
    let materials = pyrucast::ops::element_field::material_field(
        &model,
        &[("E", 1.0), ("nu", 0.3), ("rho", RHO)],
    )?;

    let m = pyrucast::ops::matrix::mass(&model, &materials)?;
    let tol = 1e-12;

    // Per-component block = ρ·(1/36)·[[4,2,1,2],[2,4,2,1],[1,2,4,2],[2,1,2,4]].
    let diag = RHO * 4.0 / 36.0; // node with itself
    let adj = RHO * 2.0 / 36.0; // edge-adjacent nodes
    let opp = RHO * 1.0 / 36.0; // diagonally-opposite node
    assert!((m.get(n[0].id(), "f_x", n[0].id(), "u_x").unwrap() - diag).abs() < tol);
    assert!((m.get(n[0].id(), "f_x", n[1].id(), "u_x").unwrap() - adj).abs() < tol);
    assert!((m.get(n[0].id(), "f_x", n[2].id(), "u_x").unwrap() - opp).abs() < tol);
    // Same for the u_y ↔ f_y block.
    assert!((m.get(n[0].id(), "f_y", n[0].id(), "u_y").unwrap() - diag).abs() < tol);
    // The mass is block-diagonal in the components: no u_y ↔ f_x coupling.
    assert!(m.get(n[0].id(), "f_x", n[0].id(), "u_y").unwrap().abs() < tol);

    // Whole-matrix sum = space_dim · ρ · area (ΣN_i = 1 ⇒ Σ_ij ∫N_iN_j = area).
    let total: f64 = m.to_dmatrix()?.sum();
    assert!(
        (total - 2.0 * RHO * 1.0).abs() < 1e-10,
        "total mass = {total}"
    );

    // Consistent (not lumped): off-diagonal terms are present.
    assert!(m.get(n[0].id(), "f_x", n[1].id(), "u_x").unwrap().abs() > 1e-6);
    Ok(())
}

#[test]
fn heat_capacity_of_unit_quad_matches_closed_form() -> Result<()> {
    const RHO: f64 = 3.0;
    const CP: f64 = 5.0;
    let (fes, n) = unit_quad()?;
    let model = model::heat_conduction(&fes, MaterialSymmetry::Isotropic)?;
    // `k` is required by the physics; `rho`/`cp` are optional and kept because
    // supplied — the capacity matrix needs them, the conductivity does not.
    let materials = pyrucast::ops::element_field::material_field(
        &model,
        &[("k", 1.0), ("rho", RHO), ("cp", CP)],
    )?;

    let c = pyrucast::ops::matrix::mass(&model, &materials)?;
    let tol = 1e-12;
    let rc = RHO * CP;
    assert!((c.get(n[0].id(), "q", n[0].id(), "T").unwrap() - rc * 4.0 / 36.0).abs() < tol);
    assert!((c.get(n[0].id(), "q", n[1].id(), "T").unwrap() - rc * 2.0 / 36.0).abs() < tol);
    assert!((c.get(n[0].id(), "q", n[2].id(), "T").unwrap() - rc * 1.0 / 36.0).abs() < tol);

    let total: f64 = c.to_dmatrix()?.sum();
    assert!((total - rc * 1.0).abs() < 1e-10, "total capacity = {total}");
    Ok(())
}

#[test]
fn lumped_mass_is_diagonal_and_conserves_total() -> Result<()> {
    const RHO: f64 = 2.0;
    let (fes, n) = unit_quad()?;
    let model = model::elasticity(
        &fes,
        Kinematics::PlaneStress,
        MaterialSymmetry::Isotropic,
        StrainMeasure::Linear,
    )?;
    let materials = pyrucast::ops::element_field::material_field(
        &model,
        &[("E", 1.0), ("nu", 0.3), ("rho", RHO)],
    )?;

    let m = pyrucast::ops::matrix::mass(&model, &materials)?;
    let lumped = pyrucast::ops::matrix::lump(&m)?;
    let tol = 1e-12;

    // Each diagonal = its consistent-mass row sum = ρ·(4+2+1+2)/36 = ρ/4.
    assert!((lumped.get(n[0].id(), "f_x", n[0].id(), "u_x").unwrap() - RHO / 4.0).abs() < tol);
    // Off-diagonals vanish.
    assert!(
        lumped
            .get(n[0].id(), "f_x", n[1].id(), "u_x")
            .unwrap()
            .abs()
            < tol
    );

    // Total mass is conserved by row-sum lumping.
    let (mc, ml): (f64, f64) = (m.to_dmatrix()?.sum(), lumped.to_dmatrix()?.sum());
    assert!((mc - ml).abs() < 1e-10, "consistent {mc} vs lumped {ml}");
    assert!((ml - 2.0 * RHO).abs() < 1e-10);
    Ok(())
}

/// A mass asks for the components it declares and nothing else: with them alone
/// it is the mass of the whole material, and each one missing is named.
#[test]
fn a_mass_asks_only_for_what_it_reads() -> Result<()> {
    let values = [
        ("E", 210.0),
        ("nu", 0.3),
        ("G", 80.0),
        ("A", 0.3),
        ("A_s", 0.25),
        ("A_sy", 0.25),
        ("A_sz", 0.2),
        ("I", 0.02),
        ("I_y", 0.02),
        ("I_z", 0.03),
        ("J", 0.04),
        ("h", 0.1),
        ("k", 5.0),
        ("cp", 3.0),
        ("D_u", 0.7),
        ("poro", 0.2),
        ("rho", 7.0),
        ("c", 11.0),
    ];
    let solid = |fes: &_| {
        let isotropic = MaterialSymmetry::Isotropic;
        model::elasticity(
            fes,
            Kinematics::PlaneStress,
            isotropic,
            StrainMeasure::Linear,
        )
    };
    let (quad, _) = unit_quad()?;
    let facet = FiniteElementSpace::lagrange1(&one_cell(ElementType::QUA4, 3)?)?;
    let bar = FiniteElementSpace::lagrange1(&one_cell(ElementType::SEG2, 2)?)?;
    let mut models = vec![
        solid(&quad)?,
        model::heat_conduction(&quad, MaterialSymmetry::Isotropic)?,
        model::fick(&quad, "u", MaterialSymmetry::Isotropic)?,
        model::acoustic_fluid(&quad)?,
        model::shell(&facet, ShellFormulation::Thick, MaterialSymmetry::Isotropic)?,
        model::truss(&bar, StrainMeasure::Linear)?,
    ];
    for dim in 1..=3 {
        let line = one_cell(ElementType::SEG2, dim)?;
        let space = |interpolation| FiniteElementSpace::new(&line, interpolation);
        models.push(model::bernoulli(&space(Interpolation::Hermite3)?)?);
        models.push(model::timoshenko(&space(Interpolation::ModelEmbedded)?)?);
    }
    for m in &models {
        let sub = m.get(0)?;
        let (label, names) = (sub.read().label(), sub.read().mass_components().unwrap());
        // The material of the mass alone, with another component in the place
        // of `missing`.
        let alone = |missing: Option<&String>| -> Result<ElementField> {
            let mut kept = names.clone();
            if let Some(at) = names.iter().position(|n| Some(n) == missing) {
                kept[at] = "other".into();
            }
            let of = |name: &String| values.iter().find(|(n, _)| n == name).map_or(1.0, |v| v.1);
            let given: Vec<f64> = kept.iter().map(of).collect();
            let zone = sub.read().fespace().unwrap().clone();
            Ok(ElementField::from_sub(
                SubElementField::from_uniform_per_component(zone, kept, &given)?,
            ))
        };
        let whole = matrix::mass(m, &material_field(m, &values)?)?.to_dmatrix()?;
        assert!(whole.amax() > 0.0, "{label}");
        let read = matrix::mass(m, &alone(None)?)?.to_dmatrix()?;
        assert_eq!(read, whole, "{label}");
        for name in &names {
            let err = matrix::mass(m, &alone(Some(name))?)
                .unwrap_err()
                .to_string();
            assert!(err.contains(&format!("{name:?}")), "{label}: {err}");
        }
    }
    Ok(())
}

/// A model with no mass asks for no material.
#[test]
fn a_model_without_a_mass_asks_for_no_material() -> Result<()> {
    let (fes, _) = unit_quad()?;
    let heat = model::heat_conduction(&fes, MaterialSymmetry::Isotropic)?;
    let exchange = model::boundary_transfer(&fes, &heat, vec!["T".into()])?;
    assert_eq!(exchange.get(0)?.read().mass_components(), None);
    let m = matrix::mass(&exchange, &ElementField::empty())?;
    assert_eq!(m.n_rows()?, 0);
    Ok(())
}

/// One cell of `et`, a unit segment or a unit square, in `dim` dimensions.
fn one_cell(et: ElementType, dim: u8) -> Result<Mesh> {
    let coords = Handle::new(Coords::new(dim)?);
    let corners = [
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [1.0, 1.0, 0.0],
        [0.0, 1.0, 0.0],
    ];
    let nodes = corners[..et.nodes_per_cell()]
        .iter()
        .map(|p| Node::create_in(coords.clone(), &p[..dim as usize]))
        .collect::<Result<Vec<_>>>()?;
    let mut mesh = Mesh::from_submesh(SubMesh::new(coords, et));
    mesh.add_cell(&nodes.iter().map(Node::id).collect::<Vec<_>>())?;
    Ok(mesh)
}
