use crate::aggregate::Aggregate;
use crate::containers::finite_element_space::{FiniteElementSpace, SubFiniteElementSpace};
use crate::containers::mesh::Mesh;
use crate::handle::Handle;
use crate::ops::mesh::intersection;

/// Restrict `fespace` to the cells of `mesh`, keeping each subspace's definition.
///
/// Zone by zone of `fespace`, in order: each subspace of the result lies on the
/// [`intersection`](fn@crate::ops::mesh::intersection) of its zone with `mesh` —
/// the cells of the zone that `mesh` holds too, same type, same nodes in the same
/// order — with the same interpolation and the same quadrature. A subspace with
/// no cell in common is absent from the result, which may be empty. One whose
/// zone is kept whole comes back **as it is**, shared: a field laid on it still
/// combines with one laid on the result. Two subspaces on one zone lie on one
/// zone again; one listed twice gives one subspace.
///
/// It is the way to a field at the Gauss points on a part of a mesh:
/// [`element_field::restrict`](fn@crate::ops::element_field::restrict)`(&f,
/// &restrict(&f.support(), &part))`.
///
/// ```
/// # use pyrucast::aggregate::Aggregate;
/// # use pyrucast::atoms::{ElementType, Node};
/// # use pyrucast::containers::finite_element_space::FiniteElementSpace;
/// # use pyrucast::coords::Coords;
/// # use pyrucast::handle::Handle;
/// # use pyrucast::ops::{finite_element_space, mesh};
/// # let coords = Handle::new(Coords::new(2).unwrap());
/// # let p = |x: f64| Node::create_in(coords.clone(), &[x, 0.0]).unwrap();
/// // Three segments, and the space on the first two.
/// let line = mesh::line(&p(0.0), &p(3.0), 3, ElementType::SEG2)?;
/// let fes = FiniteElementSpace::lagrange1(&line)?;
/// let starts = (0..3)
///     .map(|c| line.node(0, c, 0))
///     .collect::<Result<Vec<Node>, pyrucast::PyrucastError>>()?;
/// let left = mesh::elements_on(&line, &mesh::poi1_from_nodes(&starts)?, true)?;
/// let part = finite_element_space::restrict(&fes, &left);
/// assert_eq!(part.get(0)?.read().cell_count(), 2);
/// assert_eq!(part.get(0)?.read().quadrature(), fes.get(0)?.read().quadrature());
/// // Kept whole, the subspace is the subspace itself.
/// assert!(finite_element_space::restrict(&fes, &line).get(0)?.same_object(&fes.get(0)?));
/// # Ok::<(), pyrucast::PyrucastError>(())
/// ```
pub fn restrict(fespace: &FiniteElementSpace, mesh: &Mesh) -> FiniteElementSpace {
    let zones = fespace
        .mesh()
        .expect("the subspaces of `fespace` share its Coords")
        .deduplicate();
    let kept = intersection(&zones, mesh);
    let mut out = FiniteElementSpace::empty();
    for sub in &fespace.deduplicate() {
        let (zone, interpolation, quadrature) = {
            let s = sub.read();
            (s.submesh(), s.interpolation(), s.quadrature())
        };
        let (_, part) = zones
            .iter()
            .zip(&kept)
            .find(|(own, _)| own.same_object(&zone))
            .expect("`zones` holds the zone of every subspace");
        if part.read().cell_count() == 0 {
            continue;
        }
        let part = if part.same_object(&zone) {
            sub.clone()
        } else {
            Handle::new(
                SubFiniteElementSpace::new(part.clone(), interpolation, quadrature)
                    .expect("a definition that holds on a zone holds on part of its cells"),
            )
        };
        out.add_sub(part)
            .expect("the subspaces of `fespace` share its Coords");
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::atoms::{ElementType, Interpolation, Node, QuadratureRule};
    use crate::coords::Coords;

    /// A 2×2 QUA4 grid (cells 0, 1 below, 2, 3 above) and its left column
    /// (cells 0 and 2), selected through `elements_on`.
    fn grid() -> (Mesh, Mesh) {
        let coords = Handle::new(Coords::new(2).unwrap());
        let n: Vec<Node> = (0..9)
            .map(|k| Node::create_in(coords.clone(), &[(k % 3) as f64, (k / 3) as f64]).unwrap())
            .collect();
        let mut grid = Mesh::from_submesh(crate::containers::mesh::SubMesh::new(
            coords.clone(),
            ElementType::QUA4,
        ));
        for (i, j) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
            let k = 3 * j + i;
            grid.add_cell(&[n[k].id(), n[k + 1].id(), n[k + 4].id(), n[k + 3].id()])
                .unwrap();
        }
        let left: Vec<Node> = [0, 1, 3, 4, 6, 7].iter().map(|&k| n[k].clone()).collect();
        let left = crate::ops::mesh::poi1_from_nodes(&left).unwrap();
        let sel = crate::ops::mesh::elements_on(&grid, &left, true).unwrap();
        (grid, sel)
    }

    #[test]
    fn a_selection_keeps_the_definition_on_its_cells() {
        let (grid, sel) = grid();
        let fes = FiniteElementSpace::new(&grid, Interpolation::Lagrange1).unwrap();
        let part = restrict(&fes, &sel);
        assert_eq!(part.len(), 1);
        let s = part.get(0).unwrap();
        let s = s.read();
        assert_eq!(s.cell_count(), 2);
        assert_eq!(s.interpolation(), Interpolation::Lagrange1);
        assert_eq!(s.quadrature(), QuadratureRule::Gauss);
    }

    #[test]
    fn a_subspace_kept_whole_is_the_subspace_itself() {
        let (grid, _sel) = grid();
        let fes = FiniteElementSpace::new(&grid, Interpolation::Lagrange1).unwrap();
        let whole = restrict(&fes, &grid);
        assert!(whole.get(0).unwrap().same_object(&fes.get(0).unwrap()));
    }

    #[test]
    fn a_zone_is_cut_once_and_absent_when_nothing_is_left() {
        let (grid, sel) = grid();
        let choices = [
            (Interpolation::Lagrange1, QuadratureRule::Gauss),
            (Interpolation::Lagrange1, QuadratureRule::Reduced),
        ];
        let fes = FiniteElementSpace::with_choices(&grid, &choices[..1])
            .unwrap()
            .union(&FiniteElementSpace::with_choices(&grid, &choices[1..]).unwrap())
            .unwrap();
        let part = restrict(&fes, &sel).mesh().unwrap();
        assert_eq!(part.len(), 2);
        assert!(part.get(0).unwrap().same_object(&part.get(1).unwrap()));
        assert!(restrict(&fes, &crate::ops::mesh::difference(&grid, &grid)).is_empty());
        // Listed twice, a subspace is given once.
        let mut twice = FiniteElementSpace::empty();
        twice.add_subs(&fes).unwrap();
        twice.add_subs(&fes).unwrap();
        assert_eq!(restrict(&twice, &sel).len(), 2);
    }
}
