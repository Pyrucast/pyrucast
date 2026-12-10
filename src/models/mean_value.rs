//! The mean value of a variable over a set of nodes.
//!
//! [`Relations::mean_value`] writes one relation,
//!
//! ```text
//! (1/N) Σᵢ u(nodeᵢ)   =, ≥ or ≤   g
//! ```
//!
//! over the `N` distinct nodes of a mesh, held by one multiplier node at their
//! mean position. It imposes, say, the mean displacement of a face without
//! holding its shape: the force `λ/N` lands on every node alike. The mean is
//! taken node by node, each node weighing the same.

use crate::aggregate::Aggregate;
use crate::containers::mesh::{Mesh, SubMesh};
use crate::containers::model::Model;
use crate::error::{PyrucastError, Result};
use crate::handle::Handle;
use crate::models::relations::{Relations, Term};
use crate::models::transfer::{component_of, constrained_physics};
use crate::models::RelationSense;

impl Relations {
    /// One relation: the mean of `variable` over the distinct nodes of `nodes`,
    /// all zones together, `(1/N) Σᵢ u(nodeᵢ) ⋈ g` (`⋈` is `sense`, `=` by
    /// default), held by one multiplier node at their mean position.
    ///
    /// `variable` is a primal of `target`, whose dual row is read from it. The
    /// value `g` is written like that of any relation: by
    /// [`constraint_rhs_by_index`](crate::containers::model::SubModel::constraint_rhs_by_index)
    /// at index 0, or by
    /// [`constraint_rhs`](crate::containers::model::SubModel::constraint_rhs)
    /// with any node of the set — they all key the one relation. The relation
    /// copies the node ids: `nodes` stays free to change.
    ///
    /// Errors when `variable` is not a primal of `target`, or when `nodes`
    /// holds no node.
    ///
    /// ```
    /// # use pyrucast::aggregate::Aggregate;
    /// # use pyrucast::atoms::{ElementType, Node};
    /// # use pyrucast::containers::finite_element_space::FiniteElementSpace;
    /// # use pyrucast::containers::mesh::{Mesh, SubMesh};
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # use pyrucast::models::relations::Relations;
    /// # use pyrucast::models::symmetry::MaterialSymmetry;
    /// # use pyrucast::models::RelationSense;
    /// # use pyrucast::ops::model;
    /// # let coords = Handle::new(Coords::new(2)?);
    /// # let n: Vec<Node> = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]
    /// #     .iter().map(|p| Node::create_in(coords.clone(), p).unwrap()).collect();
    /// # let mut sm = SubMesh::new(coords.clone(), ElementType::TRI3);
    /// # sm.add_cell(&[n[0].id(), n[1].id(), n[2].id()])?;
    /// # let body = Mesh::from_submesh(sm);
    /// # let target = model::heat_conduction(&FiniteElementSpace::lagrange1(&body)?,
    /// #     MaterialSymmetry::Isotropic)?;
    /// // The mean temperature of the triangle's three nodes: one relation,
    /// // three terms of 1/3, one multiplier node at their centre.
    /// let mean = Relations::mean_value(&body, &target, "T", RelationSense::Equality)?;
    /// assert_eq!(mean.relation_count(), 1);
    /// assert!(mean.relation(0).iter().all(|t| t.coefficient == 1.0 / 3.0));
    /// let centre = mean.multiplier_mesh().node(0, 0, 0)?.position()?;
    /// assert!((centre[0] - 1.0 / 3.0).abs() < 1e-15 && (centre[1] - 1.0 / 3.0).abs() < 1e-15);
    /// # Ok::<(), pyrucast::PyrucastError>(())
    /// ```
    pub fn mean_value(
        nodes: &Mesh,
        target: &Model,
        variable: &str,
        sense: RelationSense,
    ) -> Result<Self> {
        let component = component_of("mean_value", target, variable)?;
        if nodes.cell_count() == 0 {
            return Err(PyrucastError::Message(
                "mean_value: nodes must hold at least one node".into(),
            ));
        }
        // Its distinct nodes, all zones together.
        let (coords, ids) = {
            let zone = nodes.to_poi1().consolidate().unit()?;
            let zone = zone.read();
            (zone.coords(), zone.connectivity().to_vec())
        };
        // One new node at the mean position of the nodes, to hold λ.
        let centre = {
            let c = coords.read();
            let mut sum = vec![0.0; c.dim() as usize];
            for &id in &ids {
                for (s, x) in sum.iter_mut().zip(c.position(id)?) {
                    *s += x;
                }
            }
            sum.iter()
                .map(|s| s / ids.len() as f64)
                .collect::<Vec<f64>>()
        };
        let multiplier = coords.write().add_node(&centre)?;
        let multipliers = Handle::new(SubMesh::poi1_from_node_ids(coords, &[multiplier])?);
        let coefficient = 1.0 / ids.len() as f64;
        let terms: Vec<Term> = ids
            .iter()
            .map(|&node| Term {
                node,
                component: 0,
                coefficient,
            })
            .collect();
        let offsets = vec![0, terms.len()];
        Ok(Self::new(
            vec![component],
            offsets,
            terms,
            multipliers,
            sense,
            constrained_physics(target, [variable]),
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::atoms::{ElementType, Node, NodeId};
    use crate::containers::finite_element_space::FiniteElementSpace;
    use crate::containers::node_field::NodeField;
    use crate::coords::Coords;
    use crate::models::symmetry::MaterialSymmetry;
    use crate::models::tensor::Kinematics;
    use crate::ops::element_field::{material_field, StrainMeasure};
    use crate::ops::{matrix, mesh, model, solver};

    /// The nodes of `mesh` at abscissa `x`, as a POI1 mesh.
    fn nodes_at(mesh: &Mesh, x: f64) -> Mesh {
        let all = SubMesh::to_poi1(&mesh.get(0).unwrap());
        let all = all.read();
        let coords = all.coords();
        let ids: Vec<NodeId> = all
            .connectivity()
            .iter()
            .copied()
            .filter(|&id| (coords.read().position(id).unwrap()[0] - x).abs() < 1e-12)
            .collect();
        Mesh::from_submesh(SubMesh::poi1_from_node_ids(coords, &ids).unwrap())
    }

    /// On a strip one cell high, with ν = 0, the end edge stays straight by
    /// symmetry: imposing its mean `u_x` imposes `u_x` itself, and the
    /// solution is that of a Dirichlet.
    #[test]
    fn matches_dirichlet_on_an_edge_that_stays_straight() {
        let coords = Handle::new(Coords::new(2).unwrap());
        let a = Node::create_in(coords.clone(), &[0.0, 0.0]).unwrap();
        let b = Node::create_in(coords, &[4.0, 0.0]).unwrap();
        let bottom = mesh::line(&a, &b, 4, ElementType::SEG2).unwrap();
        let strip = mesh::extrude(&bottom, &[0.0, 1.0], 1, None).unwrap();
        let fes = FiniteElementSpace::lagrange1(&strip).unwrap();
        let solid = model::elasticity(
            &fes,
            Kinematics::PlaneStress,
            MaterialSymmetry::Isotropic,
            StrainMeasure::Linear,
        )
        .unwrap();
        let (left, right) = (nodes_at(&strip, 0.0), nodes_at(&strip, 4.0));
        let held = model::dirichlet(&left, &solid, "u_x", RelationSense::Equality)
            .unwrap()
            .union(&model::dirichlet(&strip, &solid, "u_y", RelationSense::Equality).unwrap())
            .unwrap();
        let solve = |end: &Model, g: NodeField| -> NodeField {
            let whole = solid.union(&held).unwrap().union(end).unwrap();
            let materials = material_field(&whole, &[("E", 1.0), ("nu", 0.0)]).unwrap();
            solver::solve(&matrix::stiffness(&whole, &materials).unwrap(), &g).unwrap()
        };

        let delta = 0.01;
        let mean = model::mean_value(&right, &solid, "u_x", RelationSense::Equality).unwrap();
        let by_mean = solve(&mean, mean.constraint_rhs_by_index(&[(0, delta)]).unwrap());
        let right_ids = right.get(0).unwrap().read().connectivity().to_vec();
        let pinned = model::dirichlet(&right, &solid, "u_x", RelationSense::Equality).unwrap();
        let values: Vec<(NodeId, f64)> = right_ids.iter().map(|&id| (id, delta)).collect();
        let by_dirichlet = solve(&pinned, pinned.constraint_rhs(&values).unwrap());

        let all = SubMesh::to_poi1(&strip.get(0).unwrap())
            .read()
            .connectivity()
            .to_vec();
        for id in all {
            let m = by_mean.value(id, "u_x").unwrap();
            let d = by_dirichlet.value(id, "u_x").unwrap();
            assert!((m - d).abs() < 1e-12, "{m} vs {d}");
        }
        // Not vacuous: the end moved by δ.
        assert!((by_mean.value(right_ids[0], "u_x").unwrap() - delta).abs() < 1e-12);
    }
}
