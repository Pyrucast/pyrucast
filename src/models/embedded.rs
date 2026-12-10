//! Embedded (immersed) relations: immersed nodes tied to the interpolation
//! of a host.
//!
//! [`Relations::embedded`] ties the field of every node of an **immersed**
//! mesh (a bar, a cable, a set of points) to the interpolation of a **host**
//! mesh at the same physical location. For each immersed node `p` lodged in
//! the host cell of shape functions `Nᵢ(ξ)`, and for each constrained
//! component `c`,
//!
//! ```text
//! u_c(p) − Σᵢ Nᵢ(ξ_p)·u_c(hostᵢ) = g_c   (default g_c = 0: a rigid tie)
//! ```
//!
//! It is the archetype of a bar immersed in a volume: the bar nodes follow
//! the volumic displacement field, without the two meshes sharing nodes. It
//! **creates no node beyond its multipliers**: the immersed and host nodes are
//! the user's, cited by their ids.
//!
//! # Construction
//!
//! The coupling weights `Nᵢ(ξ_p)` are computed **once, at build time**, by
//! locating each immersed node in the host mesh
//! ([`crate::ops::geom::locate_points`]). An immersed node that lands in no
//! host cell is an error: the immersed mesh must lie within the host. The
//! immersed and host meshes must share one
//! [`Coords`](crate::coords::Coords) (their node ids are
//! Coords-relative). Fresh multiplier nodes are minted with the
//! [`barycenter`](crate::ops::mesh::barycenter()) mesher, one per relation,
//! colocated with the immersed nodes.
//!
//! # Variables
//!
//! One relation per (component × immersed node), each on a multiplier node of
//! its own. The constrained primal (e.g. `"u_x"`) is a column shared by the
//! immersed physics and the host physics; its dual (e.g. `"f_x"`), the row
//! where the reaction lands, is read from the target
//! ([`Model::dual_of`](crate::containers::model::Model::dual_of)).

use crate::aggregate::Aggregate;
use crate::containers::mesh::{Mesh, SubMesh};
use crate::containers::model::Model;
use crate::error::{PyrucastError, Result};
use crate::models::relations::{Relations, Term};
use crate::models::transfer::{component_of, constrained_physics};
use crate::models::RelationSense;
use crate::ops::geom::locate_points;
use crate::ops::mesh::barycenter;

/// Default reference-domain tolerance for locating immersed nodes in the host.
///
/// Public because [`Relations::embedded`] takes the tolerance **by value**: a
/// caller with no opinion passes this constant rather than a `None` the
/// constructor would have to test for.
///
/// ```
/// # use pyrucast::models::embedded::DEFAULT_TOL;
/// // The default tolerance is **handed over**: the constructor receives a
/// // number, never an absence to test for.
/// assert_eq!(DEFAULT_TOL, 1e-6);
/// ```
pub const DEFAULT_TOL: f64 = 1e-6;

impl Relations {
    /// The relations tying each node of `immersed` to the host interpolation
    /// of `host` at that node, for every primal of `target` in `variables`;
    /// the dual row each reaction lands in is read from `target`.
    ///
    /// Each relation — one per variable and immersed node, variable after
    /// variable — gets a multiplier node of its own. Relation `r` reads
    /// `u_c(p) − Σᵢ Nᵢ·u_c(hostᵢ) = g`: `+1` on the immersed node `p`, `−Nᵢ`
    /// on each node of its host cell. `tol` is the reference-domain slack of
    /// the point location ([`DEFAULT_TOL`] is `1e-6`). The relations copy the
    /// node ids: neither mesh is held.
    ///
    /// # Errors
    ///
    /// - a variable is not a primal of `target`, or `variables` is empty;
    /// - `immersed` and `host` do not share a `Coords`, or `immersed` carries no
    ///   node;
    /// - an immersed node lies in no host cell.
    ///
    /// ```
    /// # use pyrucast::models::symmetry::MaterialSymmetry;
    /// # use pyrucast::ops::element_field::StrainMeasure;
    /// # use pyrucast::aggregate::Aggregate;
    /// # use pyrucast::atoms::{ElementType, Node};
    /// # use pyrucast::containers::finite_element_space::FiniteElementSpace;
    /// # use pyrucast::containers::mesh::{Mesh, SubMesh};
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # use pyrucast::models::relations::Relations;
    /// # use pyrucast::ops::mesh;
    /// # let coords = Handle::new(Coords::new(2).unwrap());
    /// # let n: Vec<Node> = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]
    /// #     .iter().map(|p| Node::create_in(coords.clone(), p).unwrap()).collect();
    /// # let mut sm = SubMesh::new(coords.clone(), ElementType::TRI3);
    /// # sm.add_cell(&[n[0].id(), n[1].id(), n[2].id()]).unwrap();
    /// # let body = Mesh::from_submesh(sm);
    /// # let p: Vec<Node> = [[0.25, 0.25], [0.5, 0.25]].iter()
    /// #     .map(|q| Node::create_in(coords.clone(), q).unwrap()).collect();
    /// # let mut bar = SubMesh::new(coords.clone(), ElementType::SEG2);
    /// # bar.add_cell(&[p[0].id(), p[1].id()])?;
    /// # let immersed = Mesh::from_submesh(bar);
    /// // A bar immersed in a volume: every immersed node is tied to the host's
    /// // interpolation, with Nᵢ weights **varying from one node to the next** —
    /// // one relation per component and per node.
    /// # let target = pyrucast::ops::model::elasticity(
    /// #     &FiniteElementSpace::lagrange1(&body)?,
    /// #     pyrucast::models::tensor::Kinematics::PlaneStress, MaterialSymmetry::Isotropic, StrainMeasure::Linear)?;
    /// let e = Relations::embedded(&immersed, &body, &target,
    ///     vec!["u_x".into(), "u_y".into()], pyrucast::models::embedded::DEFAULT_TOL)?;
    /// assert_eq!(e.relation_count(), 4); // two components × two nodes
    /// // `+1` on the immersed node, then `−Nᵢ` on the three nodes of the
    /// // triangle: the weights sum to 1.
    /// let weights: f64 = e.relation(0)[1..].iter().map(|t| -t.coefficient).sum();
    /// assert!((weights - 1.0).abs() < 1e-12);
    /// # Ok::<(), pyrucast::PyrucastError>(())
    /// ```
    pub fn embedded(
        immersed: &Mesh,
        host: &Mesh,
        target: &Model,
        variables: Vec<String>,
        tol: f64,
    ) -> Result<Self> {
        let target_physics = constrained_physics(target, variables.iter().map(String::as_str));
        let components = variables
            .iter()
            .map(|v| component_of("Embedded", target, v))
            .collect::<Result<Vec<_>>>()?;
        if components.is_empty() {
            return Err(PyrucastError::Message(
                "Embedded: at least one component is required".into(),
            ));
        }

        // Immersed and host must live in the same Coords (node ids are relative).
        let coords = immersed.coords()?;
        if !coords.same_object(&host.coords()?) {
            return Err(PyrucastError::Message(
                "Embedded: immersed and host meshes must share a Coords".into(),
            ));
        }

        if immersed.cell_count() == 0 {
            return Err(PyrucastError::Message(
                "Embedded: immersed mesh carries no node".into(),
            ));
        }
        // Its distinct nodes, all zones together: one relation per node and
        // component.
        let immersed_ids = immersed
            .to_poi1()
            .consolidate()
            .unit()?
            .read()
            .connectivity()
            .to_vec();

        // Physical coordinates of the immersed nodes, then locate them.
        let points: Vec<Vec<f64>> = {
            let c = coords.read();
            immersed_ids
                .iter()
                .map(|&n| Ok(c.position(n)?.to_vec()))
                .collect::<Result<_>>()?
        };
        let located = locate_points(host, &points, tol)?;
        let missing: Vec<usize> = located
            .iter()
            .enumerate()
            .filter_map(|(i, loc)| loc.is_none().then_some(i))
            .collect();
        if let Some(&first) = missing.first() {
            return Err(PyrucastError::Message(format!(
                "Embedded: {} immersed node(s) lie outside the host mesh (first at \
                 index {first}); the immersed mesh must be contained in the host",
                missing.len(),
            )));
        }

        // Component by component, then node by node: `+1` on the immersed
        // node, `−Nᵢ` on each node of its host cell.
        let mut offsets = vec![0];
        let mut terms = Vec::new();
        for k in 0..components.len() {
            for (&node, host) in immersed_ids.iter().zip(located.iter().flatten()) {
                terms.push(Term {
                    node,
                    component: k,
                    coefficient: 1.0,
                });
                for (&node, &weight) in host.nodes.iter().zip(&host.weights) {
                    terms.push(Term {
                        node,
                        component: k,
                        coefficient: -weight,
                    });
                }
                offsets.push(terms.len());
            }
        }

        // One fresh node per relation, beside its immersed node: the immersed
        // nodes once per component, in the order of the relations.
        let repeated = SubMesh::poi1_from_node_ids(coords, &immersed_ids.repeat(components.len()))?;
        let multipliers = barycenter(&Mesh::from_submesh(repeated))?.unit()?;
        Ok(Self::new(
            components,
            offsets,
            terms,
            multipliers,
            RelationSense::Equality,
            target_physics,
        ))
    }
}

#[cfg(test)]
mod tests {

    /// A 3-D elasticity on the host mesh: the target the immersed constraint
    /// constrains, and whose duals it reads.
    fn mechanical_target(host: &Mesh) -> crate::containers::model::Model {
        let fes =
            crate::containers::finite_element_space::FiniteElementSpace::lagrange1(host).unwrap();
        crate::ops::model::elasticity(
            &fes,
            crate::models::tensor::Kinematics::Full3D,
            MaterialSymmetry::Isotropic,
            StrainMeasure::Linear,
        )
        .unwrap()
    }

    /// The target of a test whose host is a SEG2: a bar declares the same
    /// displacement primals, and that is all the constraint reads there.
    fn cible_barre(host: &Mesh) -> crate::containers::model::Model {
        let fes =
            crate::containers::finite_element_space::FiniteElementSpace::lagrange1(host).unwrap();
        crate::ops::model::truss(&fes, crate::ops::element_field::StrainMeasure::Linear).unwrap()
    }
    use super::*;
    use crate::aggregate::Aggregate;
    use crate::atoms::{ElementType, Node, NodeId};
    use crate::coords::Coords;
    use crate::handle::Handle;
    use crate::models::symmetry::MaterialSymmetry;
    use crate::models::{Contribution, MatrixKind, SubModelKind, IMPOSED, MULTIPLIER};
    use crate::ops::element_field::StrainMeasure;
    use std::collections::HashSet;

    /// Build a unit HEX8 host and a two-node bar through its interior; check the
    /// weights and the relation structure.
    fn hex_and_bar() -> (Mesh, Mesh, Handle<Coords>) {
        let coords = Handle::new(Coords::new(3).unwrap());
        let corners = [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 1.0],
            [1.0, 1.0, 1.0],
            [0.0, 1.0, 1.0],
        ];
        let hids: Vec<_> = corners
            .iter()
            .map(|c| Node::create_in(coords.clone(), c).unwrap().id())
            .collect();
        let mut hsm = SubMesh::new(coords.clone(), ElementType::HEX8);
        hsm.add_cell(&hids).unwrap();
        let host = Mesh::from_submesh(hsm);

        // Bar with two interior nodes.
        let b0 = Node::create_in(coords.clone(), &[0.25, 0.5, 0.5]).unwrap();
        let b1 = Node::create_in(coords.clone(), &[0.75, 0.5, 0.5]).unwrap();
        let mut bsm = SubMesh::new(coords.clone(), ElementType::SEG2);
        bsm.add_cell(&[b0.id(), b1.id()]).unwrap();
        let bar = Mesh::from_submesh(bsm);
        (bar, host, coords)
    }

    #[test]
    fn empty_components_rejected() {
        let (bar, host, _c) = hex_and_bar();
        assert!(
            Relations::embedded(&bar, &host, &mechanical_target(&host), vec![], DEFAULT_TOL)
                .is_err()
        );
    }

    #[test]
    fn node_outside_host_rejected() {
        let coords = Handle::new(Coords::new(3).unwrap());
        // A degenerate 1-node "host" made of a bar cell far from the immersed pt.
        let h0 = Node::create_in(coords.clone(), &[10.0, 10.0, 10.0]).unwrap();
        let h1 = Node::create_in(coords.clone(), &[11.0, 10.0, 10.0]).unwrap();
        let mut hsm = SubMesh::new(coords.clone(), ElementType::SEG2);
        hsm.add_cell(&[h0.id(), h1.id()]).unwrap();
        let host = Mesh::from_submesh(hsm);
        let p = Node::create_in(coords.clone(), &[0.0, 0.0, 0.0]).unwrap();
        let mut bsm = SubMesh::new(coords, ElementType::POI1);
        bsm.add_cell(&[p.id()]).unwrap();
        let bar = Mesh::from_submesh(bsm);
        assert!(Relations::embedded(
            &bar,
            &host,
            &cible_barre(&host),
            vec!["u_x".into()],
            DEFAULT_TOL
        )
        .is_err());
    }

    #[test]
    fn relations_have_immersed_plus_host_terms() {
        let (bar, host, _c) = hex_and_bar();
        let emb = Relations::embedded(
            &bar,
            &host,
            &mechanical_target(&host),
            vec!["u_x".into(), "u_y".into()],
            DEFAULT_TOL,
        )
        .unwrap();

        // Two components × two immersed nodes = four relations.
        assert_eq!(emb.primal_vars(), vec![MULTIPLIER]);
        assert_eq!(emb.dual_vars(), vec![IMPOSED]);
        assert_eq!(emb.relation_count(), 4);
        // Every relation on a multiplier node of its own.
        let nodes: HashSet<NodeId> = emb
            .multiplier_mesh()
            .get(0)
            .unwrap()
            .read()
            .connectivity()
            .iter()
            .copied()
            .collect();
        assert_eq!(nodes.len(), 4);

        // Each relation: +1 immersed term then 8 host terms (HEX8), weights sum 1.
        for r in 0..emb.relation_count() {
            let rel = emb.relation(r);
            assert_eq!(rel.len(), 1 + 8);
            assert_eq!(rel[0].coefficient, 1.0);
            let host_sum: f64 = rel[1..].iter().map(|t| -t.coefficient).sum();
            assert!((host_sum - 1.0).abs() < 1e-9, "host weights sum to 1");
        }

        // Two block pairs (one per component).
        let contribs = emb.contributions(MatrixKind::Stiffness, None).unwrap();
        match &contribs[0] {
            Contribution::Literal(blocks) => assert_eq!(blocks.len(), 4),
            _ => panic!("expected literal blocks"),
        }
    }
}
