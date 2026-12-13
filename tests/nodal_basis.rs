//! The generic operators and physics interpolate with **one value per node**.
//!
//! A `HERMITE3` subspace also expects slopes, a `MODEL_EMBEDDED` one has no
//! basis at all: read as if they were Lagrange, they would give a plausible and
//! wrong number. Both are refused where the question is first asked — on entry
//! of an operator, at the construction of a physics — and the message names the
//! interpolation.

use pyrucast::aggregate::Aggregate;
use pyrucast::atoms::{ElementType, Interpolation, Node};
use pyrucast::containers::element_field::{ElementField, SubElementField};
use pyrucast::containers::field::SubField;
use pyrucast::containers::finite_element_space::FiniteElementSpace;
use pyrucast::containers::mesh::{Mesh, SubMesh};
use pyrucast::containers::model::SubModel;
use pyrucast::containers::node_field::NodeField;
use pyrucast::coords::Coords;
use pyrucast::handle::Handle;
use pyrucast::models::shell::ShellFormulation;
use pyrucast::models::symmetry::MaterialSymmetry;
use pyrucast::models::tensor::Kinematics;
use pyrucast::ops::element_field::{self, StrainMeasure};
use pyrucast::ops::{measure, model, node_field};
use pyrucast::Result;

/// One cell of `element` on the given points.
fn one_cell(element: ElementType, points: &[&[f64]]) -> Result<Mesh> {
    let coords = Handle::new(Coords::new(points[0].len() as u8)?);
    let ids = points
        .iter()
        .map(|p| Ok(Node::create_in(coords.clone(), p)?.id()))
        .collect::<Result<Vec<_>>>()?;
    let mut mesh = Mesh::from_submesh(SubMesh::new(coords, element));
    mesh.add_cell(&ids)?;
    Ok(mesh)
}

/// A nodal field of uniform value 1 on the nodes of `mesh`.
fn ones(mesh: &Mesh, component: &str) -> Result<NodeField> {
    let support = SubMesh::to_poi1(&mesh.get(0)?);
    let field = NodeField::from_submesh(&support, vec![component.into()])?;
    field.get(0)?.write().set_uniform(component, 1.0)?;
    Ok(field)
}

fn assert_refused<T>(what: &str, interpolation: Interpolation, result: Result<T>) {
    let Err(err) = result else {
        panic!("{what} accepted a {interpolation} subspace");
    };
    let message = err.to_string();
    assert!(
        message.contains("one value per node") && message.contains(&format!("is {interpolation}")),
        "{what}: unhelpful message: {message}"
    );
}

#[test]
fn operators_refuse_a_basis_that_is_not_nodal() -> Result<()> {
    let mesh = one_cell(ElementType::SEG2, &[&[0.0], &[2.0]])?;
    let u = ones(&mesh, "u_x")?;
    for interpolation in [Interpolation::Hermite3, Interpolation::ModelEmbedded] {
        let fes = FiniteElementSpace::new(&mesh, interpolation)?;
        assert_refused(
            "integral",
            interpolation,
            measure::integral(&u, &fes, "u_x"),
        );
        assert_refused(
            "interp_to_gauss",
            interpolation,
            element_field::interp_to_gauss(&u, &fes),
        );
        assert_refused("gradient", interpolation, element_field::gradient(&u, &fes));
        assert_refused(
            "deformation",
            interpolation,
            element_field::deformation(&u, &fes, StrainMeasure::Linear),
        );
        let flux = ElementField::from_sub(SubElementField::from_uniform_per_component(
            fes.get(0)?,
            vec!["q_x".into()],
            &[1.0],
        )?);
        assert_refused(
            "divergence",
            interpolation,
            node_field::divergence(&flux, "q"),
        );
        // A Gauss-point field is integrated with the geometry alone.
        assert!((measure::integral_element(&flux, "q_x")? - 2.0).abs() < 1e-12);
    }
    Ok(())
}

#[test]
fn physics_refuse_a_basis_that_is_not_nodal() -> Result<()> {
    let mesh = one_cell(ElementType::SEG2, &[&[0.0], &[2.0]])?;
    let iso = MaterialSymmetry::Isotropic;
    let target = model::heat_conduction(&FiniteElementSpace::lagrange1(&mesh)?, iso)?;
    for interpolation in [Interpolation::Hermite3, Interpolation::ModelEmbedded] {
        let zone = || FiniteElementSpace::new(&mesh, interpolation)?.get(0);
        let t = || vec!["T".to_string()];
        for (what, built) in [
            ("flux", SubModel::flux(zone()?, &target, "q")),
            ("heat_conduction", SubModel::heat_conduction(zone()?, iso)),
            ("fick", SubModel::fick(zone()?, "H2", iso)),
            (
                "boundary_transfer",
                SubModel::boundary_transfer(zone()?, &target, t()),
            ),
            (
                "interface_transfer",
                SubModel::interface_transfer(zone()?, zone()?, &target, t(), 1e-9),
            ),
            ("radiation", SubModel::radiation(zone()?, &target)),
            ("acoustic_fluid", SubModel::acoustic_fluid(zone()?)),
            (
                "fluid_structure",
                SubModel::fluid_structure(zone()?, &target, &target),
            ),
        ] {
            assert_refused(what, interpolation, built);
        }
    }
    Ok(())
}

#[test]
fn a_continuum_and_a_shell_refuse_a_model_embedded_space() -> Result<()> {
    let embedded = Interpolation::ModelEmbedded;
    let iso = MaterialSymmetry::Isotropic;
    let plane = one_cell(ElementType::TRI3, &[&[0.0, 0.0], &[1.0, 0.0], &[0.0, 1.0]])?;
    assert_refused(
        "elasticity",
        embedded,
        SubModel::elasticity(
            FiniteElementSpace::new(&plane, embedded)?.get(0)?,
            Kinematics::PlaneStrain,
            iso,
            StrainMeasure::Linear,
        ),
    );
    let surface = one_cell(
        ElementType::TRI3,
        &[&[0.0, 0.0, 0.0], &[1.0, 0.0, 0.0], &[0.0, 1.0, 0.0]],
    )?;
    assert_refused(
        "shell",
        embedded,
        SubModel::shell(
            FiniteElementSpace::new(&surface, embedded)?.get(0)?,
            ShellFormulation::Thick,
            iso,
        ),
    );
    Ok(())
}

/// On the Lagrange space of the same mesh, the integral of 1 is the length.
#[test]
fn the_integral_of_one_is_the_length() -> Result<()> {
    let mesh = one_cell(ElementType::SEG2, &[&[0.0], &[2.0]])?;
    let fes = FiniteElementSpace::lagrange1(&mesh)?;
    let integral = measure::integral(&ones(&mesh, "w")?, &fes, "w")?;
    assert!((integral - 2.0).abs() < 1e-12, "{integral}");
    Ok(())
}
