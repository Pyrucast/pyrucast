use crate::aggregate::Aggregate;
use crate::containers::finite_element_space::{FiniteElementSpace, SubFiniteElementSpace};
use crate::containers::mesh::Mesh;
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
/// subspace lie on one subspace again.
///
/// The materials and the state follow by
/// [`element_field::restrict`](fn@crate::ops::element_field::restrict) on the
/// space of the result. [`Model::fespace`] holds the subspaces of the laws only:
/// those of a load or an exchange are added to it.
///
/// What a physics holds per cell follows the cells kept. An interface is cut by
/// its first side, the second one following. A constraint has no cells of its own:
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
    // Each subspace is cut once: the laws of one subspace go on sharing theirs.
    let mut cut: Vec<(Handle<SubFiniteElementSpace>, FiniteElementSpace)> = Vec::new();
    let mut out = Model::empty();
    for handle in model {
        let sub = handle.read();
        let Some(own) = sub.fespace() else {
            return Err(PyrucastError::Message(format!(
                "restrict: {} has no cells of its own to cut down — take the constraints out \
                 first, with `model.exclude(\"constraint\")`, and declare them again on what is left",
                sub.label()
            )));
        };
        let k = match cut.iter().position(|(met, _)| met.same_object(own)) {
            Some(k) => k,
            None => {
                let mut alone = FiniteElementSpace::empty();
                alone
                    .add_sub(own.clone())
                    .expect("an empty space takes any subspace");
                cut.push((own.clone(), finite_element_space::restrict(&alone, mesh)));
                cut.len() - 1
            }
        };
        // One subspace, or none when no cell is left.
        for part in &cut[k].1 {
            let kept = if part.same_object(own) {
                handle.clone()
            } else {
                let law = sub.as_kind().laid_on(part.clone());
                Handle::new(law.expect("a physics with a subspace can be laid on another"))
            };
            out.add_sub(kept)
                .expect("the sub-models of `model` share its Coords");
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::atoms::{ElementType, Node};
    use crate::containers::mesh::SubMesh;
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
