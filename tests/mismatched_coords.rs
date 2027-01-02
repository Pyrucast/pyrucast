//! Operators given operands on two `Coords`.
//!
//! A node id only names a node inside its own `Coords`. On two of them, the
//! same numbers stand for other nodes: an operator that matched them would give
//! a result, and a wrong one. Every operator below is called twice: with both
//! operands on one body, where it must work, then with the second one taken
//! from an identical body on a `Coords` of its own, where it must refuse.

mod common;

use pyrucast::aggregate::Aggregate;
use pyrucast::atoms::{ElementType, Node, NodeId};
use pyrucast::containers::element_field::ElementField;
use pyrucast::containers::evolution::{Evolution, OutOfRange};
use pyrucast::containers::field::{Field, SubField};
use pyrucast::containers::finite_element_space::FiniteElementSpace;
use pyrucast::containers::matrix::Matrix;
use pyrucast::containers::mesh::{Mesh, SubMesh};
use pyrucast::containers::model::Model;
use pyrucast::containers::node_field::NodeField;
use pyrucast::coords::Coords;
use pyrucast::handle::Handle;
use pyrucast::models::shell::ShellFormulation;
use pyrucast::models::symmetry::MaterialSymmetry;
use pyrucast::models::RelationSense;
use pyrucast::ops::element_field::StrainMeasure;
use pyrucast::ops::export::arrays::{to_arrays, ElementLayout};
use pyrucast::ops::export::{vtm, vtm::VtkField, VtkEncoding};
use pyrucast::ops::mesh::arrays::NodeOrder;
use pyrucast::ops::solver::{Mode, Normalization, RelationMethod, SolveOptions};
use pyrucast::ops::{element_field, field, matrix, measure, mesh, model, node_field, solver};
use pyrucast::Result;

/// A square plate in space on a `Coords` of its own, and everything the
/// operators read on it.
struct Body {
    plate: Mesh,
    fes: FiniteElementSpace,
    /// The six unknowns of a shell, and a temperature.
    solution: NodeField,
    /// One component `k` at the Gauss points, worth 1.
    at_gauss: ElementField,
    /// One edge of the plate as a beam, and its material.
    edge: FiniteElementSpace,
    section: ElementField,
    heat: Model,
    conductivity: ElementField,
    /// The temperature held at one corner.
    held: Model,
    /// A node above the plate, kept out of it.
    contact: Model,
    stiffness: Matrix,
    /// The stiffness of the plate held at one corner.
    held_stiffness: Matrix,
    flux: NodeField,
    modes: Vec<Mode>,
    modal: NodeField,
}

const SHELL_UNKNOWNS: [&str; 6] = ["u_x", "u_y", "u_z", "r_x", "r_y", "r_z"];

impl Body {
    fn new() -> Result<Self> {
        let coords = Handle::new(Coords::new(3)?);
        let corners: Vec<Node> = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]
            .iter()
            .map(|[x, y]| Node::create_in(coords.clone(), &[*x, *y, 0.0]))
            .collect::<Result<_>>()?;
        let mut plate = Mesh::from_submesh(SubMesh::new(coords.clone(), ElementType::QUA4));
        plate.add_cell(&corners.iter().map(Node::id).collect::<Vec<_>>())?;
        let fes = FiniteElementSpace::lagrange1(&plate)?;
        let mut names: Vec<String> = SHELL_UNKNOWNS.map(String::from).to_vec();
        names.push("T".into());
        let solution = NodeField::new(&plate, names)?;
        solution.get(0)?.write().set_uniform("T", 1.0)?;
        let at_gauss = ElementField::new(&fes, vec!["k".into()])?;
        at_gauss.get(0)?.write().set_uniform("k", 1.0)?;

        let mut edge = Mesh::from_submesh(SubMesh::new(coords.clone(), ElementType::SEG2));
        edge.add_cell(&[corners[0].id(), corners[1].id()])?;
        let edge = FiniteElementSpace::lagrange1(&edge)?;
        let section = ElementField::new(&edge, ["E", "I_y", "I_z"].map(String::from).to_vec())?;
        for name in ["E", "I_y", "I_z"] {
            section.get(0)?.write().set_uniform(name, 1.0)?;
        }

        let heat = model::heat_conduction(&fes, MaterialSymmetry::Isotropic)?;
        let held = model::dirichlet(
            &mesh::poi1_from_nodes(&corners[..1])?,
            &heat,
            "T",
            RelationSense::Equality,
        )?;
        let conductivity =
            element_field::material_field(&heat, &[("k", 2.0), ("rho", 1.0), ("cp", 1.0)])?;
        let stiffness = matrix::stiffness(&heat, &conductivity)?;
        let held_stiffness = matrix::stiffness(&heat.union(&held)?, &conductivity)?;
        let above = Node::create_in(coords.clone(), &[0.5, 0.5, 0.1])?;
        let contact = model::contact(
            &mesh::poi1_from_nodes(&[above])?,
            &plate,
            &model::truss(&edge, StrainMeasure::Linear)?,
            false,
        )?;
        let flux = NodeField::new(&plate, vec!["q".into()])?;
        flux.get(0)?.write().set_uniform("q", 1.0)?;
        let modes = solver::eigen(
            &held_stiffness,
            &matrix::mass(&heat, &conductivity)?,
            2,
            0.0,
            Normalization::Mass,
        )?;
        let modal = NodeField::new(&modes[0].support, vec!["alpha".into()])?;
        Ok(Self {
            plate,
            fes,
            solution,
            at_gauss,
            edge,
            section,
            heat,
            conductivity,
            held,
            contact,
            stiffness,
            held_stiffness,
            flux,
            modes,
            modal,
        })
    }

    /// The components `names` of the solution.
    fn of(&self, names: &[&str]) -> NodeField {
        self.solution.filter_components(names)
    }

    /// The solution held from t = 0 to t = 1.
    fn in_time(&self) -> Result<Evolution> {
        let frames = [(0.0, &self.solution), (1.0, &self.solution)];
        let mut series = Evolution::from_node_fields(&frames, OutOfRange::Error)?;
        series.set_abscissa_types(vec!["t".into()])?;
        Ok(series)
    }
}

/// `op` must work on the first body and refuse the second one, for its `Coords`.
fn refuses<T>(name: &str, [own, foreign]: &[Body; 2], op: impl Fn(&Body) -> Result<T>) {
    if let Err(e) = op(own) {
        panic!("{name}: refused on one Coords: {e}");
    }
    match op(foreign) {
        Ok(_) => panic!("{name}: accepted on two Coords"),
        Err(e) => assert!(
            e.to_string().contains("mismatched Coords"),
            "{name}: refused for another reason: {e}"
        ),
    }
}

#[test]
fn the_products_and_the_sum_of_matrices() -> Result<()> {
    let bodies = [Body::new()?, Body::new()?];
    let own = &bodies[0];
    let (k, t) = (&own.stiffness, own.of(&["T"]));
    refuses("Ka + Kb", &bodies, |b| k + &b.stiffness);
    refuses("Ka - Kb", &bodies, |b| k - &b.stiffness);
    refuses("K * x", &bodies, |b| k * &b.of(&["T"]));
    let pairs = Some(&[("T", "q")][..]);
    refuses("xty, nodes", &bodies, |b| t.dot_field(&b.flux, pairs));
    refuses("xty, Gauss points", &bodies, |b| {
        own.at_gauss.dot_field(&b.at_gauss, None)
    });
    refuses("psca, nodes", &bodies, |b| field::psca(&t, &b.of(&["T"])));
    refuses("psca, Gauss points", &bodies, |b| {
        field::psca(&own.at_gauss, &b.at_gauss)
    });
    Ok(())
}

/// The sum reads the order of the first matrix, which has no place for the nodes
/// of a longer one: the refusal comes before.
#[test]
fn a_renumbered_matrix_is_refused_like_another() -> Result<()> {
    let bar = |cells: usize| -> Result<Matrix> {
        let coords = Handle::new(Coords::new(1)?);
        let start = Node::create_in(coords.clone(), &[0.0])?;
        let end = Node::create_in(coords, &[1.0])?;
        let line = mesh::line(&start, &end, cells, ElementType::SEG2)?;
        let fes = FiniteElementSpace::lagrange1(&line)?;
        let heat = model::heat_conduction(&fes, MaterialSymmetry::Isotropic)?;
        matrix::stiffness(&heat, &element_field::material_field(&heat, &[("k", 1.0)])?)
    };
    let (short, long) = (bar(2)?, bar(4)?);
    let coords = short.coords()?;
    let mut reversed: Vec<NodeId> = coords.read().iter_live().collect();
    reversed.reverse();
    coords.write().set_permutation(reversed)?;
    assert!((&short + &short).is_ok());
    let refusal = (&short + &long).err().map(|e| e.to_string());
    assert_eq!(refusal.as_deref(), Some("mismatched Coords"));
    Ok(())
}

#[test]
fn every_way_to_solve() -> Result<()> {
    let bodies = [Body::new()?, Body::new()?];
    for relations in [RelationMethod::Lagrange, RelationMethod::Eliminate] {
        let options = SolveOptions {
            relations,
            ..Default::default()
        };
        refuses(&format!("solve, {relations:?}"), &bodies, |b| {
            solver::solve_with_options(&bodies[0].held_stiffness, &b.flux, &options)
        });
    }
    let mass = matrix::mass(&bodies[0].heat, &bodies[0].conductivity)?;
    let norm = Normalization::Mass;
    refuses("eigen", &bodies, |b| {
        solver::eigen(&b.held_stiffness, &mass, 2, 0.0, norm)
    });
    refuses("quadratic_eigen", &bodies, |b| {
        solver::quadratic_eigen(&mass, &b.stiffness, &mass, norm)
    });
    Ok(())
}

#[test]
fn the_fields_read_at_the_gauss_points() -> Result<()> {
    let bodies = [Body::new()?, Body::new()?];
    let own = &bodies[0];
    let fes = &own.fes;
    refuses("gradient", &bodies, |b| {
        element_field::gradient(&b.solution, fes)
    });
    refuses("interp_to_gauss", &bodies, |b| {
        element_field::interp_to_gauss(&b.solution, fes)
    });
    refuses("deformation", &bodies, |b| {
        let u = b.of(&["u_x", "u_y", "u_z"]);
        element_field::deformation(&u, fes, StrainMeasure::Linear)
    });
    refuses("strain", &bodies, |b| {
        element_field::strain(&own.heat, &b.solution, &own.conductivity)
    });
    refuses("beam_deformation", &bodies, |b| {
        element_field::beam_deformation(&b.solution, &own.edge, &own.section)
    });
    refuses("shell_deformation", &bodies, |b| {
        element_field::shell_deformation(&b.solution, fes, ShellFormulation::Thick)
    });
    refuses("integral", &bodies, |b| {
        measure::integral(&b.solution, fes, "T")
    });
    Ok(())
}

/// The wall is found by its nodes in the fluid, which orients it, and in the
/// structure.
#[test]
fn the_wall_between_a_fluid_and_a_structure() -> Result<()> {
    let bodies = [Body::new()?, Body::new()?];
    let wall = &bodies[0].fes;
    let plate =
        |b: &Body| model::shell(&b.fes, ShellFormulation::Thick, MaterialSymmetry::Isotropic);
    let fluid = |b: &Body| {
        let below = mesh::extrude(&b.plate, &[0.0, 0.0, -1.0], 1, None)?;
        model::acoustic_fluid(&FiniteElementSpace::lagrange1(&below)?)
    };
    let (own_plate, own_fluid) = (plate(&bodies[0])?, fluid(&bodies[0])?);
    refuses("fluid_structure, fluid", &bodies, |b| {
        model::fluid_structure(wall, &own_plate, &fluid(b)?)
    });
    refuses("fluid_structure, structure", &bodies, |b| {
        model::fluid_structure(wall, &plate(b)?, &own_fluid)
    });
    Ok(())
}

/// These pair two fields by subspace: one from elsewhere would have no
/// counterpart, and give an empty field.
#[test]
fn the_fields_paired_by_subspace() -> Result<()> {
    let bodies = [Body::new()?, Body::new()?];
    let own = &bodies[0];
    let tensor = |b: &Body| {
        let names = ["A_xx", "A_xy", "A_xz", "A_yy", "A_yz", "A_zz"];
        ElementField::new(&b.fes, names.map(String::from).to_vec())
    };
    let a = tensor(own)?;
    refuses("tensor_dot", &bodies, |b| {
        element_field::tensor_dot(&a, &tensor(b)?, "A", "A", "p")
    });
    refuses("tensor_ddot", &bodies, |b| {
        element_field::tensor_ddot(&a, &tensor(b)?, "A", "A")
    });
    refuses("thermal_strain, temperature", &bodies, |b| {
        element_field::thermal_strain(&own.heat, &b.at_gauss, &own.conductivity, 20.0)
    });
    refuses("thermal_strain, material", &bodies, |b| {
        element_field::thermal_strain(&own.heat, &own.at_gauss, &b.conductivity, 20.0)
    });
    Ok(())
}

#[test]
fn the_operators_on_a_model_or_a_basis() -> Result<()> {
    let bodies = [Body::new()?, Body::new()?];
    let own = &bodies[0];
    // A relation reads the solution at its own nodes, and no state.
    refuses("internal_forces", &bodies, |b| {
        node_field::internal_forces(
            &own.held,
            &ElementField::empty(),
            &b.solution,
            &ElementField::empty(),
        )
    });
    refuses("update_contact", &bodies, |b| {
        model::update_contact(&own.contact, &b.solution)
    });
    refuses("recombine", &bodies, |b| {
        node_field::recombine(&b.modal, &own.modes)
    });
    refuses("project_on_basis, field", &bodies, |b| {
        node_field::project_on_basis(&b.flux, &own.modes)
    });
    refuses("project_on_basis, matrix", &bodies, |b| {
        matrix::project_on_basis(&b.stiffness, &own.modes)
    });
    Ok(())
}

#[test]
fn the_exports() -> Result<()> {
    let bodies = [Body::new()?, Body::new()?];
    let own = &bodies[0];
    let groups = [("plate".to_string(), &own.plate)];
    refuses("to_arrays, nodes", &bodies, |b| {
        to_arrays(&groups, &[&b.solution], &[], NodeOrder::Pyrucast, 1)
    });
    refuses("to_arrays, Gauss points", &bodies, |b| {
        let field = (&b.at_gauss, ElementLayout::Cell);
        to_arrays(&groups, &[], &[field], NodeOrder::Pyrucast, 1)
    });

    let dir = common::TempDir::new("pyrucast_mismatched_coords");
    let path = dir.join("plate.vtm");
    let write = |field: VtkField<'_>| vtm::write(&groups, &[field], &path, VtkEncoding::Ascii);
    refuses("vtm, nodes", &bodies, |b| {
        write(VtkField::Node(&b.solution))
    });
    refuses("vtm, Gauss points", &bodies, |b| {
        write(VtkField::Element(&b.at_gauss))
    });
    refuses("vtm, a series", &bodies, |b| {
        write(VtkField::Evolution(&b.in_time()?))
    });
    Ok(())
}

/// A refused export writes no file, even with a first field that fits.
#[test]
fn a_refused_export_writes_nothing() -> Result<()> {
    let [own, other] = [Body::new()?, Body::new()?];
    let dir = common::TempDir::new("pyrucast_mismatched_coords");
    vtm::write(
        &[("plate".into(), &own.plate)],
        &[VtkField::Node(&own.solution), VtkField::Node(&other.flux)],
        &dir.join("plate.vtm"),
        VtkEncoding::Ascii,
    )
    .unwrap_err();
    assert_eq!(std::fs::read_dir(&*dir).unwrap().count(), 0);
    Ok(())
}

#[test]
fn the_union_of_evolutions() -> Result<()> {
    let bodies = [Body::new()?, Body::new()?];
    let own = &bodies[0];
    refuses("nodes", &bodies, |b| own.in_time()?.union(&b.in_time()?));
    let at_gauss = |b: &Body| {
        let frames = [(0.0, &b.at_gauss), (1.0, &b.at_gauss)];
        Evolution::from_element_fields(&frames, OutOfRange::Error)
    };
    refuses("Gauss points", &bodies, |b| {
        at_gauss(own)?.union(&at_gauss(b)?)
    });
    Ok(())
}

/// An aggregate without zones names no node: it agrees with every `Coords`.
#[test]
fn an_empty_operand_is_never_refused() -> Result<()> {
    let own = Body::new()?;
    let (k, t) = (&own.stiffness, own.of(&["T"]));
    let nothing = NodeField::empty();
    assert_eq!((k + &Matrix::empty())?.len(), k.len());
    assert!((k * &nothing)?.value(own.plate.node(0, 0, 0)?.id(), "q")? == 0.0);
    assert_eq!(t.dot_field(&nothing, None)?, 0.0);
    assert!(field::psca(&t, &nothing)?.is_empty());
    let no_space = FiniteElementSpace::empty();
    assert!(element_field::interp_to_gauss(&t, &no_space)?.is_empty());
    let groups = [("plate".to_string(), &own.plate)];
    let arrays = to_arrays(&groups, &[&nothing], &[], NodeOrder::Pyrucast, 1)?;
    assert!(arrays.node_fields[0].values.is_empty());
    assert!(model::update_contact(&Model::empty(), &t)?.is_empty());
    Ok(())
}

#[cfg(feature = "viz")]
mod plots {
    use super::*;
    use pyrucast::viz::{render_submesh_with_field, ColorScale, FieldArg, View};
    use std::path::Path;

    /// `mesh` coloured by the temperature of `field`.
    fn plot(mesh: &Mesh, field: &NodeField, save: Option<&Path>) -> Result<()> {
        let (field, scale) = (FieldArg::Node(field), ColorScale::default());
        mesh.plot_with_field(View::iso(), save, field, Some("T"), scale, 0, None)
    }

    /// The first submesh of `mesh`, coloured in the same way.
    fn plot_zone(mesh: &Mesh, field: &NodeField, save: Option<&Path>) -> Result<()> {
        let (field, scale) = (FieldArg::Node(field), ColorScale::default());
        let view = View::iso();
        render_submesh_with_field(&mesh.get(0)?, field, Some("T"), scale, 0, view, save, None)
    }

    /// The last frame of `series` on `mesh`.
    fn plot_series(mesh: &Mesh, series: &Evolution, save: Option<&Path>) -> Result<()> {
        let (mesh, scale) = (Some(mesh), ColorScale::default());
        let view = View::iso();
        series.plot(
            view,
            save,
            mesh,
            Some("T"),
            scale,
            0,
            None,
            None,
            None,
            None,
        )
    }

    #[test]
    fn a_plot_refuses_a_field_from_elsewhere() -> Result<()> {
        let bodies = [Body::new()?, Body::new()?];
        let plate = &bodies[0].plate;
        let dir = common::TempDir::new("pyrucast_mismatched_coords");
        let path = dir.join("plate.svg");
        let save = Some(path.as_path());
        refuses("mesh.plot", &bodies, |b| plot(plate, &b.solution, save));
        refuses("zone.plot", &bodies, |b| {
            plot_zone(plate, &b.solution, save)
        });
        refuses("evolution.plot", &bodies, |b| {
            plot_series(plate, &b.in_time()?, save)
        });
        Ok(())
    }

    /// Without a file the plot goes to a window: the refusal comes first.
    #[test]
    fn a_plot_refuses_before_it_opens_a_window() -> Result<()> {
        let [own, other] = [Body::new()?, Body::new()?];
        for refused in [
            plot(&own.plate, &other.solution, None),
            plot_zone(&own.plate, &other.solution, None),
            plot_series(&own.plate, &other.in_time()?, None),
        ] {
            let message = refused.unwrap_err().to_string();
            assert!(message.contains("mismatched Coords"), "{message}");
        }
        Ok(())
    }

    /// The multipliers of a model without constraint are a mesh without zone:
    /// any field is drawn on it, and colours nothing.
    #[test]
    fn a_mesh_without_zone_is_drawn_with_any_field() -> Result<()> {
        let own = Body::new()?;
        let dir = common::TempDir::new("pyrucast_mismatched_coords");
        let path = dir.join("nothing.svg");
        let nothing = own.heat.multiplier_mesh();
        plot(&nothing, &own.solution, Some(&path))?;
        nothing.plot_with_field(
            View::iso(),
            Some(&path),
            FieldArg::Element(&own.at_gauss),
            None,
            ColorScale::default(),
            0,
            None,
        )
    }
}
