//! Immersed nodes bound to a host interpolation.

use super::single;
use crate::containers::mesh::Mesh;
use crate::containers::model::{Model, SubModel};
use crate::error::Result;

/// Embedded (immersed) constraint `Model` (a single sub-model) tying each
/// node of `immersed` to the interpolation of `host` at that node, for every
/// primal of `target` in `variables`. Parent-level operator
/// — see [`SubModel::embedded`] and
/// [`Relations::embedded`](crate::models::relations::Relations::embedded) for the
/// coupling weights, the per-component variable names and the errors.
///
/// The supports come first — `immersed`, which carries the relations, then
/// `host`, which interpolates — and the model they constrain after them.
/// `tol` is the location tolerance, a gap in the host's **reference** element,
/// without dimension; the Python face defaults it to
/// [`DEFAULT_TOL`](crate::models::embedded::DEFAULT_TOL) (`1e-6`).
///
/// ```
/// # use pyrucast::ops::element_field::StrainMeasure;
/// # use pyrucast::aggregate::Aggregate;
/// # use pyrucast::atoms::{ElementType, Node};
/// # use pyrucast::containers::finite_element_space::FiniteElementSpace;
/// # use pyrucast::containers::mesh::{Mesh, SubMesh};
/// # use pyrucast::containers::model::{Model, SubModel};
/// # use pyrucast::coords::Coords;
/// # use pyrucast::handle::Handle;
/// # use pyrucast::models::tensor::Kinematics;
/// # use pyrucast::models::symmetry::MaterialSymmetry;
/// # use pyrucast::models::{Physics, RelationSense};
/// # use pyrucast::ops::mesh;
/// # use pyrucast::ops::model;
/// # let coords = Handle::new(Coords::new(2).unwrap());
/// # let n: Vec<Node> = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]
/// #     .iter().map(|p| Node::create_in(coords.clone(), p).unwrap()).collect();
/// # let mut sm = SubMesh::new(coords.clone(), ElementType::TRI3);
/// # sm.add_cell(&[n[0].id(), n[1].id(), n[2].id()]).unwrap();
/// # let maillage = Mesh::from_submesh(sm);
/// # let fes = FiniteElementSpace::lagrange1(&maillage).unwrap();
/// # let zone = fes.get(0).unwrap();
/// # let impose = mesh::poi1_from_nodes(&n[..1]).unwrap();
/// # let mut barre = SubMesh::new(coords.clone(), ElementType::SEG2);
/// # let p: Vec<_> = [[0.25, 0.25], [0.5, 0.25]].iter()
/// #     .map(|q| Node::create_in(coords.clone(), q).unwrap()).collect();
/// # barre.add_cell(&[p[0].id(), p[1].id()])?;
/// # let immergee = Mesh::from_submesh(barre);
/// # let cible = pyrucast::ops::model::elasticity(
/// #     &FiniteElementSpace::lagrange1(&maillage)?,
/// #     pyrucast::models::tensor::Kinematics::PlaneStress, MaterialSymmetry::Isotropic, StrainMeasure::Linear)?;
/// let m = model::embedded(&immergee, &maillage, &cible,
///     vec!["u_x".into(), "u_y".into()], pyrucast::models::embedded::DEFAULT_TOL)?;
/// assert_eq!(m.len(), 1);
/// # Ok::<(), pyrucast::PyrucastError>(())
/// ```
pub fn embedded(
    immersed: &Mesh,
    host: &Mesh,
    target: &Model,
    variables: Vec<String>,
    tol: f64,
) -> Result<Model> {
    single(SubModel::embedded(immersed, host, target, variables, tol)?)
}
