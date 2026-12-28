use crate::aggregate::Aggregate;
use crate::atoms::NodeId;
use crate::containers::field::ABSENT_ROW;
use crate::containers::finite_element_space::{FiniteElementSpace, SubFiniteElementSpace};
use crate::containers::mesh::{Mesh, SubMesh};
use crate::containers::model::Model;
use crate::error::{PyrucastError, Result};
use crate::handle::Handle;
use crate::ops::finite_element_space;

/// Restrict `model` to the cells of `mesh`, keeping the settings of each law.
///
/// Sub-model by sub-model, in order: the same physics with the same settings, on
/// its own subspace cut down by
/// [`finite_element_space::restrict`](fn@crate::ops::finite_element_space::restrict)
/// — the cells that `mesh` holds too, same type, same nodes in the same order. A
/// sub-model with no cell in common is absent from the result, which may be
/// empty; one kept whole comes back **as it is**, shared. Laws that lay on one
/// subspace lie on one subspace again, and those on one zone on one zone.
///
/// The materials and the state follow by
/// [`element_field::restrict`](fn@crate::ops::element_field::restrict) on the
/// space of the result. [`Model::fespace`] holds the subspaces of the laws only:
/// those of a load or an exchange are added to it.
///
/// What a physics holds per cell follows the cells kept. An interface is cut by
/// its first side, the second one following: it goes on sharing its zone with the
/// laws that keep the same cells of it. A constraint has no cells of its own:
/// it is refused, and [`Model::exclude`] takes it out.
///
/// ```
/// # use pyrucast::aggregate::Aggregate;
/// # use pyrucast::atoms::{ElementType, Node};
/// # use pyrucast::containers::finite_element_space::FiniteElementSpace;
/// # use pyrucast::coords::Coords;
/// # use pyrucast::handle::Handle;
/// # use pyrucast::models::symmetry::MaterialSymmetry;
/// # use pyrucast::models::{Physics, RelationSense};
/// # use pyrucast::ops::{mesh, model};
/// # let coords = Handle::new(Coords::new(2).unwrap());
/// # let p = |x: f64| Node::create_in(coords.clone(), &[x, 0.0]).unwrap();
/// # let line = mesh::line(&p(0.0), &p(3.0), 3, ElementType::SEG2)?;
/// # let starts = (0..3)
/// #     .map(|c| line.node(0, c, 0))
/// #     .collect::<Result<Vec<Node>, pyrucast::PyrucastError>>()?;
/// // Three segments that conduct heat, and the first two.
/// let left = mesh::elements_on(&line, &mesh::poi1_from_nodes(&starts)?, true)?;
/// let fes = FiniteElementSpace::lagrange1(&line)?;
/// let heat = model::heat_conduction(&fes, MaterialSymmetry::Isotropic)?;
/// assert_eq!(model::restrict(&heat, &left)?.fespace()?.mesh()?.cell_count(), 2);
/// // A support has no cells to choose from.
/// let held = model::dirichlet(
///     &mesh::poi1_from_nodes(&starts[..1])?, &heat, "T", RelationSense::Equality)?;
/// let whole = heat.union(&held)?;
/// assert!(model::restrict(&whole, &left).is_err());
/// assert_eq!(whole.exclude(Physics::Constraint).restrict(&left)?.len(), 1);
/// # Ok::<(), pyrucast::PyrucastError>(())
/// ```
pub fn restrict(model: &Model, mesh: &Mesh) -> Result<Model> {
    // The subspace of each sub-model, in order.
    let mut spaces = FiniteElementSpace::empty();
    for handle in model {
        let sub = handle.read();
        let Some(own) = sub.fespace() else {
            return Err(PyrucastError::Message(format!(
                "restrict: {} has no cells of its own to cut down — take the constraints out \
                 first, with `model.exclude(\"constraint\")`, and declare them again on what is left",
                sub.label()
            )));
        };
        spaces
            .add_sub(own.clone())
            .expect("the sub-models of `model` share its Coords");
    }
    let parts = cut_down(&spaces.deduplicate(), mesh);
    let mut facing_parts: Vec<Cut> = Vec::new();
    let mut out = Model::empty();
    for (handle, own) in model.iter().zip(&spaces) {
        let Some((_, part)) = parts.iter().find(|(from, _)| from.same_object(own)) else {
            continue;
        };
        let kept = if part.same_object(own) {
            handle.clone()
        } else {
            let sub = handle.read();
            let law = sub.as_kind();
            let facing = law.facing().map(|side| {
                let facing = facing_part(own, part, side, parts.iter().chain(&facing_parts));
                facing_parts.push((side.clone(), facing.clone()));
                facing
            });
            Handle::new(
                law.laid_on(part.clone(), facing)
                    .expect("a physics with a subspace can be laid on another"),
            )
        };
        out.add_sub(kept)
            .expect("the sub-models of `model` share its Coords");
    }
    Ok(out)
}

/// A subspace, and what is left of it once cut down.
type Cut = (Handle<SubFiniteElementSpace>, Handle<SubFiniteElementSpace>);

/// The subspaces of `spaces` that keep a cell of `mesh`, each with the part it keeps.
///
/// Those of one zone are cut together: they keep the same cells, on one zone
/// again, or none of them is left.
fn cut_down(spaces: &FiniteElementSpace, mesh: &Mesh) -> Vec<Cut> {
    let zones = spaces
        .mesh()
        .expect("the subspaces of `spaces` share its Coords")
        .deduplicate();
    let mut parts = Vec::new();
    for zone in &zones {
        let mut on_zone = FiniteElementSpace::empty();
        for sub in spaces {
            if sub.read().submesh().same_object(zone) {
                on_zone
                    .add_sub(sub.clone())
                    .expect("the subspaces of `spaces` share its Coords");
            }
        }
        let kept = finite_element_space::restrict(&on_zone, mesh);
        parts.extend(on_zone.iter().cloned().zip(kept.iter().cloned()));
    }
    parts
}

/// The cells of `side` facing those of `own` that `part` keeps, under the
/// definition of `side`: cell `i` of the result faces cell `i` of `part`.
///
/// When one of `cut` already holds these very cells of the zone of `side`, the
/// result lies on its zone, and is that subspace if it was cut from `side`.
fn facing_part<'a>(
    own: &Handle<SubFiniteElementSpace>,
    part: &Handle<SubFiniteElementSpace>,
    side: &Handle<SubFiniteElementSpace>,
    cut: impl Iterator<Item = &'a Cut>,
) -> Handle<SubFiniteElementSpace> {
    let (own, part) = (own.read().submesh(), part.read().submesh());
    let places = own.read().cells_in(&part.read());
    let (zone, interpolation, quadrature) = {
        let s = side.read();
        (s.submesh(), s.interpolation(), s.quadrature())
    };
    let (coords, element_type, color, kept) = {
        let z = zone.read();
        let npc = z.element_type().nodes_per_cell();
        let kept: Vec<NodeId> = z
            .connectivity()
            .chunks_exact(npc)
            .zip(places)
            .filter(|&(_, place)| place != ABSENT_ROW)
            .flat_map(|(cell, _)| cell.iter().copied())
            .collect();
        (z.coords(), z.element_type(), z.face_color(), kept)
    };
    let mut on_zone = None;
    for (from, to) in cut {
        let there = to.read().submesh();
        if from.read().submesh().same_object(&zone) && there.read().connectivity() == kept {
            if from.same_object(side) {
                return to.clone();
            }
            on_zone = Some(there);
        }
    }
    let zone = on_zone.unwrap_or_else(|| {
        let mut new = SubMesh::from_connectivity(coords, element_type, kept)
            .expect("the facing cells are cells of `side`, on its Coords");
        new.set_face_color(color);
        Handle::new(new)
    });
    Handle::new(
        SubFiniteElementSpace::new(zone, interpolation, quadrature)
            .expect("a definition that holds on a zone holds on part of its cells"),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::atoms::{ElementType, Interpolation, Node, QuadratureRule};
    use crate::coords::Coords;
    use crate::models::symmetry::MaterialSymmetry;
    use crate::ops::mesh;

    /// Five segments that conduct heat and let hydrogen through, on one space.
    fn line_model() -> (Mesh, Model) {
        let coords = Handle::new(Coords::new(1).unwrap());
        let end = |x: f64| Node::create_in(coords.clone(), &[x]).unwrap();
        let line = mesh::line(&end(0.0), &end(5.0), 5, ElementType::SEG2).unwrap();
        let fes = FiniteElementSpace::lagrange1(&line).unwrap();
        let isotropic = MaterialSymmetry::Isotropic;
        let model = crate::ops::model::heat_conduction(&fes, isotropic)
            .unwrap()
            .union(&crate::ops::model::fick(&fes, "H2", isotropic).unwrap())
            .unwrap();
        (line, model)
    }

    /// The cells of these ranks of `line`, in this order, on a zone of their own.
    fn cells(line: &Mesh, ranks: &[usize]) -> Mesh {
        let zone = line.get(0).unwrap();
        let ids: Vec<_> = ranks
            .iter()
            .flat_map(|&c| zone.read().connectivity()[2 * c..2 * c + 2].to_vec())
            .collect();
        let part = SubMesh::from_connectivity(line.coords().unwrap(), ElementType::SEG2, ids);
        Mesh::from_submesh(part.unwrap())
    }

    #[test]
    fn the_zones_are_those_of_the_model_whatever_the_zones_of_the_mesh() {
        let (line, model) = line_model();
        // Cell 1 lies in the two zones of the mesh: it is kept once.
        let two = cells(&line, &[3, 1]).union(&cells(&line, &[0, 1])).unwrap();
        let part = restrict(&model, &two).unwrap().fespace().unwrap();
        assert_eq!(part.len(), 2);
        assert_eq!(part.get(0).unwrap().read().cell_count(), 3);
        // The two laws still share their subspace.
        assert!(part.get(0).unwrap().same_object(&part.get(1).unwrap()));
    }

    #[test]
    fn two_subspaces_of_one_zone_lie_on_one_zone_again() {
        let (line, model) = line_model();
        let reduced = [(Interpolation::Lagrange1, QuadratureRule::Reduced)];
        let other = FiniteElementSpace::with_choices(&line, &reduced).unwrap();
        let radiation = crate::ops::model::radiation(&other, &model).unwrap();
        let both = model.union(&radiation).unwrap();
        let part = restrict(&both, &cells(&line, &[1, 2])).unwrap();
        let space = |k: usize| part.get(k).unwrap().read().fespace().unwrap().clone();
        assert!(!space(0).same_object(&space(2)));
        let zone = |k: usize| space(k).read().submesh();
        assert!(zone(0).same_object(&zone(2)));
    }

    /// Two exchanges between the same two sides, and one of the second side with
    /// the outside. Whatever the mesh holds of the second side, the exchanges share
    /// both sides again, the second one with the cells facing the first; the law
    /// of the outside lies on the same zone when it keeps the same cells.
    #[test]
    fn exchanges_between_two_sides_share_them_again() {
        let (line, bodies) = line_model();
        let facing = mesh::translate(&line, &[0.0]).unwrap();
        let (side_a, side_b) = (
            FiniteElementSpace::lagrange1(&line).unwrap(),
            FiniteElementSpace::lagrange1(&facing).unwrap(),
        );
        let exchange = |variable: &str| {
            let names = vec![variable.to_string()];
            crate::ops::model::interface_transfer(&side_a, &side_b, &bodies, names, 1e-9).unwrap()
        };
        let outside = FiniteElementSpace::lagrange1(&facing).unwrap();
        let outside =
            crate::ops::model::boundary_transfer(&outside, &bodies, vec!["T".into()]).unwrap();
        let whole = exchange("T").union(&exchange("c_H2")).unwrap();
        let whole = whole.union(&outside).unwrap();
        let first = cells(&line, &[0, 1]);
        let with = |ranks: &[usize]| first.union(&cells(&facing, ranks)).unwrap();
        for (kept, laws, one_zone) in [
            (with(&[]), 2, false),
            (with(&[0, 1]), 3, true),
            (with(&[1, 2]), 3, false),
        ] {
            let part = restrict(&whole, &kept).unwrap();
            assert_eq!(part.len(), laws);
            let sides = |k: usize| {
                let sub = part.get(k).unwrap();
                let sub = sub.read();
                let law = sub.as_kind();
                (law.fespace().unwrap().clone(), law.facing().cloned())
            };
            let ((a, b), (other_a, other_b)) = (sides(0), sides(1));
            let b = b.unwrap();
            assert!(a.same_object(&other_a) && b.same_object(&other_b.unwrap()));
            let zone = b.read().submesh();
            let faced = cells(&facing, &[0, 1]).get(0).unwrap();
            assert_eq!(zone.read().connectivity(), faced.read().connectivity());
            if laws == 3 {
                let outside = sides(2).0.read().submesh();
                assert_eq!(outside.same_object(&zone), one_zone);
            }
        }
    }

    #[test]
    fn a_law_kept_whole_is_shared() {
        let (line, model) = line_model();
        let whole = restrict(&model, &cells(&line, &[4, 3, 2, 1, 0])).unwrap();
        // The union recognises duplicates by identity: nothing is counted twice.
        assert_eq!(model.union(&whole).unwrap().len(), 2);
    }

    #[test]
    fn a_law_with_nothing_in_common_is_absent() {
        let (line, model) = line_model();
        let left = restrict(&model, &cells(&line, &[0, 1])).unwrap();
        assert!(restrict(&left, &cells(&line, &[3])).unwrap().is_empty());
        // Another `Coords` is another place.
        let (elsewhere, _) = line_model();
        assert!(restrict(&model, &elsewhere).unwrap().is_empty());
    }
}
