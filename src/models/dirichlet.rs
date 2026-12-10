//! Dirichlet relations: `u = u_d` on a set of nodes.
//!
//! [`Relations::dirichlet`] writes one relation `1 · u(node) ⋈ u_d` per
//! distinct node of a mesh supplied by the user, `imposed_mesh`, of any
//! element type, all zones together (`⋈` is the sense, `=` by default).
//!
//! Each relation gets a multiplier node of its own, minted by the
//! [`barycenter`](crate::ops::mesh::barycenter()) mesher beside its
//! constrained node. The user reaches them through
//! [`Relations::multiplier_mesh`], or never touches them at all:
//! [`SubModel::constraint_rhs`](crate::containers::model::SubModel::constraint_rhs)
//! writes `u_d` keyed by the constrained node.
//!
//! The constrained primal (e.g. `"T"`) is an unknown of the **target**, and
//! its dual (e.g. `"q"`), the row the reaction lands in, is read from it: the
//! `T → q` map belongs to the target.

use crate::aggregate::Aggregate;
use crate::containers::mesh::Mesh;
use crate::containers::model::Model;
use crate::error::{PyrucastError, Result};
use crate::models::relations::{Relations, Term};
use crate::models::transfer::{component_of, constrained_physics};
use crate::models::RelationSense;
use crate::ops::mesh::barycenter;

impl Relations {
    /// The relations `variable = u_d` on the nodes of `imposed_mesh`, one per
    /// node, each with a multiplier node of its own minted beside it.
    ///
    /// `imposed_mesh` is any mesh: its distinct nodes, all zones together, are
    /// the constrained nodes — `imposed_mesh.to_poi1().consolidate()`. A node
    /// that several zones share gets one relation, not one per zone (two would
    /// leave the system singular). The relations copy the node ids: the mesh
    /// stays free to change, and changing it changes nothing here.
    ///
    /// `variable` is a primal of `target`, whose dual row (e.g. `"q"`) is read
    /// from it.
    ///
    /// `sense` turns the relations unilateral: `GreaterEqual` imposes
    /// `u ≥ u_d` (`LessEqual`: `u ≤ u_d`), enforced only while in contact — such
    /// a model is solved by the active-set operator
    /// [`solve`](crate::ops::solver::solve).
    ///
    /// Errors when `variable` is not a primal of `target`, or when
    /// `imposed_mesh` holds no node.
    ///
    /// ```
    /// # use pyrucast::models::symmetry::MaterialSymmetry;
    /// # use pyrucast::aggregate::Aggregate;
    /// # use pyrucast::atoms::{ElementType, Node};
    /// # use pyrucast::containers::finite_element_space::FiniteElementSpace;
    /// # use pyrucast::containers::mesh::{Mesh, SubMesh};
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # use pyrucast::models::relations::Relations;
    /// # use pyrucast::models::RelationSense;
    /// # use pyrucast::ops::mesh;
    /// # let coords = Handle::new(Coords::new(2).unwrap());
    /// # let n: Vec<Node> = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]
    /// #     .iter().map(|p| Node::create_in(coords.clone(), p).unwrap()).collect();
    /// # let mut sm = SubMesh::new(coords.clone(), ElementType::TRI3);
    /// # sm.add_cell(&[n[0].id(), n[1].id(), n[2].id()]).unwrap();
    /// # let body = Mesh::from_submesh(sm);
    /// # let fes = FiniteElementSpace::lagrange1(&body).unwrap();
    /// # let imposed = mesh::poi1_from_nodes(&n[..1]).unwrap();
    /// # let target = pyrucast::ops::model::heat_conduction(&fes, MaterialSymmetry::Isotropic).unwrap();
    /// let d = Relations::dirichlet(&imposed, &target, "T", RelationSense::Equality)?;
    /// // The multiplier node is the relation's own, minted beside the
    /// // imposed node.
    /// let m = d.multiplier_mesh();
    /// assert_eq!(m.cell_count(), 1);
    /// assert_ne!(m.node(0, 0, 0)?.id(), n[0].id());
    /// assert_eq!(m.node(0, 0, 0)?.position()?, vec![0.0, 0.0]);
    /// // A variable the target does not assemble is refused.
    /// assert!(Relations::dirichlet(&imposed, &target, "u_x", RelationSense::Equality).is_err());
    /// // Any mesh will do: the triangle holds its three nodes.
    /// let all = Relations::dirichlet(&body, &target, "T", RelationSense::Equality)?;
    /// assert_eq!(all.relation_count(), 3);
    /// # Ok::<(), pyrucast::PyrucastError>(())
    /// ```
    pub fn dirichlet(
        imposed_mesh: &Mesh,
        target: &Model,
        variable: &str,
        sense: RelationSense,
    ) -> Result<Self> {
        let component = component_of("Dirichlet", target, variable)?;
        if imposed_mesh.cell_count() == 0 {
            return Err(PyrucastError::Message(
                "Dirichlet: imposed_mesh must constrain at least one node".into(),
            ));
        }
        // Its distinct nodes, all zones together: one relation `1 · u(node)`
        // per node, held by a multiplier node beside it.
        let imposed = imposed_mesh.to_poi1().consolidate();
        let multipliers = barycenter(&imposed)?.unit()?;
        let terms: Vec<Term> = imposed
            .unit()?
            .read()
            .connectivity()
            .iter()
            .map(|&node| Term {
                node,
                component: 0,
                coefficient: 1.0,
            })
            .collect();
        let offsets = (0..=terms.len()).collect();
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
    use crate::aggregate::Aggregate;
    use crate::atoms::{ElementType, Node, NodeId};
    use crate::containers::finite_element_space::FiniteElementSpace;
    use crate::containers::mesh::SubMesh;
    use crate::containers::node_field::NodeField;
    use crate::coords::Coords;
    use crate::handle::Handle;
    use crate::models::symmetry::MaterialSymmetry;
    use crate::ops::{element_field, matrix, mesh, model, node_field, solver};
    use std::collections::HashSet;

    /// The README plate: 10 cm of steel, 20 × 20 QUA4, heated throughout.
    /// Returns the plate, its finite-element space and its conduction model.
    fn plate() -> (Mesh, FiniteElementSpace, Model) {
        let coords = Handle::new(Coords::new(2).unwrap());
        let a = Node::create_in(coords.clone(), &[0.0, 0.0]).unwrap();
        let b = Node::create_in(coords, &[0.10, 0.0]).unwrap();
        let edge = mesh::line(&a, &b, 20, ElementType::SEG2).unwrap();
        let plate = mesh::extrude(&edge, &[0.0, 0.10], 20, None).unwrap();
        let fes = FiniteElementSpace::lagrange1(&plate).unwrap();
        let conduction = model::heat_conduction(&fes, MaterialSymmetry::Isotropic).unwrap();
        (plate, fes, conduction)
    }

    /// Solve the heated plate with `T = 0` held on `imposed`.
    fn solve_holding(fes: &FiniteElementSpace, conduction: &Model, imposed: &Mesh) -> NodeField {
        let held = model::dirichlet(imposed, conduction, "T", RelationSense::Equality).unwrap();
        let source = model::flux(fes, conduction, "q").unwrap();
        let whole = conduction.union(&held).unwrap().union(&source).unwrap();
        let materials =
            element_field::material_field(&whole, &[("k", 50.0), ("phi_q", 1.0e6)]).unwrap();
        let k = matrix::stiffness(&whole, &materials).unwrap();
        let rhs = node_field::external_forces(&whole, &materials).unwrap();
        solver::solve(&k, &rhs).unwrap()
    }

    /// The distinct node ids of `mesh`, counted here, apart from `to_poi1`.
    fn distinct_nodes(mesh: &Mesh) -> HashSet<NodeId> {
        mesh.iter()
            .flat_map(|zone| zone.read().connectivity().to_vec())
            .collect()
    }

    #[test]
    fn holds_an_edge_as_its_nodes() {
        let (plate, fes, conduction) = plate();
        let border = mesh::border(&plate, None).unwrap();
        let on_edge =
            Relations::dirichlet(&border, &conduction, "T", RelationSense::Equality).unwrap();

        // One relation per border node: 80 of them, counted apart.
        assert_eq!(distinct_nodes(&border).len(), 80);
        assert_eq!(on_edge.relation_count(), 80);

        // The edge and its nodes solve to the same temperature, node by node (to rounding:
        // the solver is the one step allowed not to be bitwise reproducible).
        let nodes: Vec<NodeId> = SubMesh::to_poi1(&plate.get(0).unwrap())
            .read()
            .connectivity()
            .to_vec();
        let t_edge = solve_holding(&fes, &conduction, &border);
        let t_points = solve_holding(&fes, &conduction, &mesh::to_poi1(&border));
        let edge_values = t_edge.values_at(&nodes, "T").unwrap();
        let points_values = t_points.values_at(&nodes, "T").unwrap();
        let t_max = edge_values.iter().cloned().fold(f64::MIN, f64::max);
        for (e, p) in edge_values.iter().zip(&points_values) {
            assert!((e - p).abs() <= 1e-12 * t_max, "{e} vs {p}");
        }
        assert!((t_max - 14.76).abs() < 5e-3, "T max = {t_max}");
    }

    #[test]
    fn gives_a_node_two_zones_share_one_relation() {
        // A bar a–b–d, held on its two segments as two zones sharing `b`.
        let coords = Handle::new(Coords::new(1).unwrap());
        let a = Node::create_in(coords.clone(), &[0.0]).unwrap();
        let b = Node::create_in(coords.clone(), &[1.0]).unwrap();
        let d = Node::create_in(coords, &[2.0]).unwrap();
        let bar = mesh::line(&a, &d, 2, ElementType::SEG2).unwrap();
        let halves = mesh::line(&a, &b, 1, ElementType::SEG2)
            .unwrap()
            .union(&mesh::line(&b, &d, 1, ElementType::SEG2).unwrap())
            .unwrap();
        assert_eq!(halves.len(), 2);
        let fes = FiniteElementSpace::lagrange1(&bar).unwrap();
        let conduction = model::heat_conduction(&fes, MaterialSymmetry::Isotropic).unwrap();

        let held =
            Relations::dirichlet(&halves, &conduction, "T", RelationSense::Equality).unwrap();
        // One relation per distinct node: a, b, d.
        assert_eq!(distinct_nodes(&halves).len(), 3);
        assert_eq!(held.relation_count(), 3);

        // `b` is held once, so the system solves.
        let whole = conduction
            .union(&model::dirichlet(&halves, &conduction, "T", RelationSense::Equality).unwrap())
            .unwrap();
        let materials = element_field::material_field(&whole, &[("k", 1.0)]).unwrap();
        let k = matrix::stiffness(&whole, &materials).unwrap();
        let rhs = node_field::external_forces(&whole, &materials).unwrap();
        let t = solver::solve(&k, &rhs).unwrap();
        assert_eq!(t.value(b.id(), "T").unwrap(), 0.0);
    }
}
