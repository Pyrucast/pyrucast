//! Multi-point relations: linear relations between degrees of freedom, given
//! zone by zone.
//!
//! [`Relations::mpc`] writes, for each relation `r`,
//!
//! ```text
//! Σₖ aₖ · u(nodeₖ, varₖ) = g
//! ```
//!
//! It generalises [`Relations::dirichlet`], whose relations are the single
//! term `1 · u = u_d`.
//!
//! # One mesh per term
//!
//! Each term is a `(mesh, variable, coefficient)` triple, its mesh POI1. All
//! term meshes are paired **element for element**: relation `r` links the
//! `r`-th cell of *every* term mesh. So a periodicity between two surfaces of
//! `N` nodes is `N` relations at once, with no loop over the nodes. The paired
//! meshes must list their nodes in the same order, which is the **user's
//! responsibility** (cell `r` of each mesh must be geometric partners).
//!
//! Each relation gets a multiplier node of its own, minted by the
//! [`barycenter`](crate::ops::mesh::barycenter()) mesher beside the node of
//! the first term. Each term's variable is a primal of the target model, whose
//! dual — the row into which the force `aₖ·λ` is added, the opposite of the
//! reaction — is read from it.

use crate::aggregate::Aggregate;
use crate::atoms::ElementType;
use crate::containers::mesh::{Mesh, SubMesh};
use crate::containers::model::Model;
use crate::error::{PyrucastError, Result};
use crate::handle::ReadGuard;
use crate::models::relations::{Relations, Term};
use crate::models::transfer::{component_of, constrained_physics};
use crate::models::RelationSense;
use crate::ops::mesh::barycenter;

impl Relations {
    /// The relations `Σₖ aₖ·u(nodeₖ, varₖ) ⋈ g` (`⋈` is `sense`, `=` by
    /// default), one per cell of the term meshes: relation `r` takes the
    /// `r`-th cell of every term mesh, each term given as
    /// `(mesh, variable, coefficient)`. The relations go zone after zone, then
    /// cell after cell.
    ///
    /// Every variable is a primal of `target`, whose dual row is read from it;
    /// to tie two bodies modelled apart, pass their union (`a | b`). Every term
    /// mesh must be POI1, share one [`Coords`](crate::coords::Coords), and pair
    /// element for element (same number of zones, same cell count per zone).
    /// The relations copy the node ids: the meshes stay free to change.
    ///
    /// A non-equality `sense` turns the relations unilateral (enforced only
    /// while active); such a model is solved by the active-set operator
    /// [`solve`](crate::ops::solver::solve).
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
    /// # let fes = FiniteElementSpace::lagrange1(&Mesh::from_submesh(sm)).unwrap();
    /// # let a = mesh::poi1_from_nodes(&n[..1])?;
    /// # let b = mesh::poi1_from_nodes(&n[1..2])?;
    /// # let target = pyrucast::ops::model::heat_conduction(&fes, MaterialSymmetry::Isotropic)?;
    /// let m = Relations::mpc(&[(&a, "T", 1.0), (&b, "T", -1.0)], &target, RelationSense::Equality)?;
    /// // One multiplier node per relation, minted beside the first term's node.
    /// assert_eq!(m.multiplier_mesh().node(0, 0, 0)?.position()?, vec![0.0, 0.0]);
    /// // A variable the target does not assemble is refused.
    /// assert!(Relations::mpc(&[(&a, "u_x", 1.0)], &target, RelationSense::Equality).is_err());
    /// # Ok::<(), pyrucast::PyrucastError>(())
    /// ```
    pub fn mpc(terms: &[(&Mesh, &str, f64)], target: &Model, sense: RelationSense) -> Result<Self> {
        let Some(&(first, _, _)) = terms.first() else {
            return Err(PyrucastError::Message(
                "Mpc: at least one term is required".into(),
            ));
        };
        if first.cell_count() == 0 {
            return Err(PyrucastError::Message(
                "Mpc: the terms must carry at least one relation".into(),
            ));
        }
        let n_sub = first.len();
        // NodeIds are Coords-relative: every mesh must share it.
        let coords = first.coords()?;
        let counts: Vec<usize> = first.into_iter().map(|sm| sm.read().cell_count()).collect();

        // Every term: a primal of the target, shared Coords, same zone count,
        // POI1 + equal cell counts. Its component is the rank of its pair
        // among the distinct pairs of the terms.
        let mut components: Vec<(String, String)> = Vec::new();
        let mut ranks = Vec::with_capacity(terms.len());
        for (t_idx, &(mesh, variable, _)) in terms.iter().enumerate() {
            let component = component_of("Mpc", target, variable)?;
            if !mesh.coords()?.same_object(&coords) {
                return Err(PyrucastError::Message(format!(
                    "Mpc: term {t_idx} mesh must share the Coords of term 0"
                )));
            }
            if mesh.len() != n_sub {
                return Err(PyrucastError::Message(format!(
                    "Mpc: term 0 has {n_sub} submesh(es) but term {t_idx} has {}",
                    mesh.len()
                )));
            }
            for (i, term_sm) in mesh.into_iter().enumerate() {
                let (tet, tcount) = {
                    let s = term_sm.read();
                    (s.element_type(), s.cell_count())
                };
                if tet != ElementType::POI1 {
                    return Err(PyrucastError::Message(format!(
                        "Mpc: term {t_idx} submesh {i} must be POI1, got {tet}"
                    )));
                }
                if tcount != counts[i] {
                    return Err(PyrucastError::Message(format!(
                        "Mpc: term {t_idx} submesh {i} has {tcount} node(s) but term 0 has {}",
                        counts[i]
                    )));
                }
            }
            ranks.push(match components.iter().position(|c| *c == component) {
                Some(k) => k,
                None => {
                    components.push(component);
                    components.len() - 1
                }
            });
        }

        // Relation `r` of zone `i`: the `r`-th node of zone `i` of every term.
        let mut offsets = vec![0];
        let mut stored = Vec::with_capacity(first.cell_count() * terms.len());
        for (i, &count) in counts.iter().enumerate() {
            // One guard per term, all held together. Two terms may name the
            // same zone: two read guards on one object, which the lock allows
            // (see `handle.rs`, Concurrency).
            let zones: Vec<ReadGuard<SubMesh>> = terms
                .iter()
                .map(|(mesh, _, _)| mesh.items()[i].read())
                .collect();
            for r in 0..count {
                for ((zone, &(_, _, coefficient)), &component) in
                    zones.iter().zip(terms).zip(&ranks)
                {
                    stored.push(Term {
                        node: zone.connectivity()[r],
                        component,
                        coefficient,
                    });
                }
                offsets.push(stored.len());
            }
        }

        // One nature when every term constrains the same physics; a relation
        // across two physics belongs to neither.
        let target_physics = constrained_physics(target, terms.iter().map(|&(_, v, _)| v));
        // One fresh node per relation, beside the first term's node, zone
        // after zone in one zone.
        let multipliers = barycenter(first)?.consolidate().unit()?;
        Ok(Self::new(
            components,
            offsets,
            stored,
            multipliers,
            sense,
            target_physics,
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::atoms::{Node, NodeId};
    use crate::coords::Coords;
    use crate::handle::Handle;
    use crate::models::symmetry::MaterialSymmetry;
    use crate::models::{SubModelKind, IMPOSED, MULTIPLIER};

    /// A conduction on a segment: the target a relation constrains.
    fn conduction_target(coords: &Handle<Coords>, a: &Node) -> Model {
        let b = Node::create_in(coords.clone(), &[2.0]).unwrap();
        let mut sm = SubMesh::new(coords.clone(), ElementType::SEG2);
        sm.add_cell(&[a.id(), b.id()]).unwrap();
        let fes = crate::containers::finite_element_space::FiniteElementSpace::lagrange1(
            &Mesh::from_submesh(sm),
        )
        .unwrap();
        crate::ops::model::heat_conduction(&fes, MaterialSymmetry::Isotropic).unwrap()
    }

    fn poi1(node: &Node) -> Mesh {
        Mesh::from_submesh(SubMesh::poi1_from_nodes(std::slice::from_ref(node)).unwrap())
    }

    #[test]
    fn empty_terms_rejected() {
        let coords = Handle::new(Coords::new(1).unwrap());
        let n = Node::create_in(coords.clone(), &[0.0]).unwrap();
        let target = conduction_target(&coords, &n);
        assert!(Relations::mpc(&[], &target, Default::default()).is_err());
    }

    #[test]
    fn mismatched_cell_count_rejected() {
        let coords = Handle::new(Coords::new(1).unwrap());
        let a = Node::create_in(coords.clone(), &[0.0]).unwrap();
        let b = Node::create_in(coords.clone(), &[1.0]).unwrap();
        // Second term with two nodes, but the first has one → rejected.
        let mut term_sm = SubMesh::new(coords.clone(), ElementType::POI1);
        term_sm.add_cell(&[a.id()]).unwrap();
        term_sm.add_cell(&[b.id()]).unwrap();
        let two = Mesh::from_submesh(term_sm);
        let one = poi1(&a);
        let target = conduction_target(&coords, &a);
        assert!(Relations::mpc(
            &[(&one, "T", 1.0), (&two, "T", 1.0)],
            &target,
            Default::default()
        )
        .is_err());
    }

    #[test]
    fn relations_flatten_terms() {
        let coords = Handle::new(Coords::new(1).unwrap());
        let a = Node::create_in(coords.clone(), &[0.0]).unwrap();
        let b = Node::create_in(coords.clone(), &[1.0]).unwrap();
        let mesh_a = poi1(&a);
        let mesh_b = poi1(&b);
        let target = conduction_target(&coords, &a);
        let mpc = Relations::mpc(
            &[(&mesh_a, "T", 2.0), (&mesh_b, "T", -3.0)],
            &target,
            Default::default(),
        )
        .unwrap();

        // The names of every constraint relation.
        assert_eq!(mpc.primal_vars(), vec![MULTIPLIER.to_string()]);
        assert_eq!(mpc.dual_vars(), vec![IMPOSED.to_string()]);

        // One relation carrying both terms, in order, with their coefficients,
        // and a multiplier node of its own.
        assert_eq!(mpc.relation_count(), 1);
        let multiplier = mpc.multiplier_mesh().node(0, 0, 0).unwrap().id();
        assert_ne!(multiplier, a.id());
        assert_ne!(multiplier, b.id());
        let terms: Vec<(NodeId, f64)> = mpc
            .relation(0)
            .iter()
            .map(|t| (t.node, t.coefficient))
            .collect();
        assert_eq!(terms, [(a.id(), 2.0), (b.id(), -3.0)]);
    }
}
