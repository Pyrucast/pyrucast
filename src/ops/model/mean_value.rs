//! Imposed mean value of a variable over a set of nodes (Lagrange multiplier).

use super::single;
use crate::containers::mesh::Mesh;
use crate::containers::model::{Model, SubModel};
use crate::error::Result;
use crate::models::RelationSense;

/// Mean-value `Model` (a single sub-model) imposing the mean of `variable`, a
/// primal of `target`, over the distinct nodes of `nodes` — any mesh, all
/// zones together: one relation `(1/N) Σᵢ u(nodeᵢ) = g`, through one Lagrange
/// multiplier at their mean position. Parent-level operator — see
/// [`SubModel::mean_value`] and
/// [`Relations::mean_value`](crate::models::relations::Relations::mean_value)
/// for the errors.
///
/// The support comes first, then the model it constrains, as for every
/// operator of [`crate::ops::model`]. The Python face defaults `sense` to
/// `RelationSense::Equality`.
///
/// ```
/// # use pyrucast::atoms::{ElementType, Node};
/// # use pyrucast::containers::finite_element_space::FiniteElementSpace;
/// # use pyrucast::containers::mesh::{Mesh, SubMesh};
/// # use pyrucast::coords::Coords;
/// # use pyrucast::handle::Handle;
/// # use pyrucast::models::symmetry::MaterialSymmetry;
/// # use pyrucast::models::RelationSense;
/// # use pyrucast::ops::{mesh, model};
/// # let coords = Handle::new(Coords::new(2).unwrap());
/// # let n: Vec<Node> = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]
/// #     .iter().map(|p| Node::create_in(coords.clone(), p).unwrap()).collect();
/// # let mut sm = SubMesh::new(coords.clone(), ElementType::TRI3);
/// # sm.add_cell(&[n[0].id(), n[1].id(), n[2].id()]).unwrap();
/// # let maillage = Mesh::from_submesh(sm);
/// # let fes = FiniteElementSpace::lagrange1(&maillage).unwrap();
/// let cible = model::heat_conduction(&fes, MaterialSymmetry::Isotropic)?;
/// // The mean temperature of an edge, whatever its shape along it.
/// let edge = mesh::border(&maillage, None)?;
/// let mean = model::mean_value(&edge, &cible, "T", RelationSense::Equality)?;
/// // Its value is keyed by any node of the edge.
/// assert!(mean.constraint_rhs(&[(n[1].id(), 20.0)]).is_ok());
/// # Ok::<(), pyrucast::PyrucastError>(())
/// ```
pub fn mean_value(
    nodes: &Mesh,
    target: &Model,
    variable: &str,
    sense: RelationSense,
) -> Result<Model> {
    single(SubModel::mean_value(nodes, target, variable, sense)?)
}
