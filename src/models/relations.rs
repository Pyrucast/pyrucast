//! Linear relations between unknowns, imposed through Lagrange multipliers.
//!
//! [`Relations`] is the one sub-model that stores them,
//!
//! ```text
//! Σₖ aₖ · u(nodeₖ, primalₖ)   =, ≥ or ≤   g
//! ```
//!
//! one relation per multiplier node. It carries no material and no
//! constitutive law. Functions build it, each in its own file:
//! [`Relations::dirichlet`] (one term `1 · u` per node), [`Relations::mpc`]
//! (terms given zone by zone), [`Relations::embedded`] (a node tied to the
//! interpolation of a host) and [`Relations::mean_value`] (one relation, the
//! mean over a set of nodes). A [`Contact`](crate::models::contact::Contact)
//! holds one, and builds it again at each update.
//!
//! # Variables
//!
//! Every relation owns the same pair of variables:
//!
//! - [`MULTIPLIER`] — its primal: the Lagrange multiplier `λ`, on its
//!   multiplier node, whose solved value is the opposite of the reaction;
//! - [`IMPOSED`] — its dual: the relation's row, and the slot, on the
//!   multiplier node, where the right-hand side `g` is written in the load
//!   field (see
//!   [`SubModel::constraint_rhs`](crate::containers::model::SubModel::constraint_rhs)).
//!
//! Each term's primal is an unknown of the model the relation acts on, whose
//! dual — the row the force `aₖ · λ` lands in — is read from that model.
//!
//! # The zones it holds
//!
//! None of the caller's: the terms copy the node ids, and the caller's zones
//! stay free to change. Its own zones are the multiplier nodes, the rows of
//! `C`, and for each component the nodes its terms cite, the columns of that
//! component's block. They are sealed from the start.

use crate::aggregate::Aggregate;
use crate::atoms::NodeId;
use crate::containers::matrix::{hash_name, hash_nodes, mint_pair, FNV_SEED};
use crate::containers::matrix::{DofOrdering, SubMatrix, Symmetry};
use crate::containers::mesh::{Mesh, SubMesh};
use crate::containers::node_field::{NodeField, SubNodeField};
use crate::dump::DumpOptions;
use crate::handle::{Handle, ReadGuard};
use crate::models::transfer::constraint_physics;
use crate::models::{Physics, RelationSense, SubModelKind, IMPOSED, MULTIPLIER};
use nalgebra_sparse::CooMatrix;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

/// The `expect` of a block: its zones are POI1 and size its triplets.
const BLOCK: &str = "the zones of the relations are POI1 and size their triplets";

/// One term `coefficient · u(node, primal)` of a relation; `component`
/// indexes the `(primal, dual)` pairs of its [`Relations`].
///
/// ```
/// # use pyrucast::atoms::{ElementType, Node};
/// # use pyrucast::containers::finite_element_space::FiniteElementSpace;
/// # use pyrucast::containers::mesh::{Mesh, SubMesh};
/// # use pyrucast::coords::Coords;
/// # use pyrucast::handle::Handle;
/// # use pyrucast::models::relations::Relations;
/// # use pyrucast::models::symmetry::MaterialSymmetry;
/// # use pyrucast::models::RelationSense;
/// # use pyrucast::ops::{mesh, model};
/// # let coords = Handle::new(Coords::new(2)?);
/// # let n: Vec<Node> = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]
/// #     .iter().map(|p| Node::create_in(coords.clone(), p).unwrap()).collect();
/// # let mut sm = SubMesh::new(coords.clone(), ElementType::TRI3);
/// # sm.add_cell(&[n[0].id(), n[1].id(), n[2].id()])?;
/// # let fes = FiniteElementSpace::lagrange1(&Mesh::from_submesh(sm))?;
/// # let target = model::heat_conduction(&fes, MaterialSymmetry::Isotropic)?;
/// let held = Relations::dirichlet(&mesh::poi1_from_nodes(&n[..1])?, &target, "T",
///     RelationSense::Equality)?;
/// // `T = g` at the node: one term, of coefficient 1, on the pair (T, q).
/// let t = held.relation(0)[0];
/// assert_eq!((t.node, t.coefficient), (n[0].id(), 1.0));
/// assert_eq!(held.components()[t.component], ("T".to_string(), "q".to_string()));
/// # Ok::<(), pyrucast::PyrucastError>(())
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Term {
    /// The node whose unknown the term weighs.
    pub node: NodeId,
    /// The rank of the term's `(primal, dual)` pair in
    /// [`Relations::components`].
    pub component: usize,
    /// The coefficient `aₖ`.
    pub coefficient: f64,
}

/// Linear relations between unknowns, each held by a Lagrange multiplier of
/// its own: `Σₖ aₖ · u(nodeₖ, primalₖ)  =, ≥ or ≤  g`, the values `g` given
/// apart. The force `aₖ · λ` lands in the dual row of each term's primal.
///
/// See the module documentation for its variables and its zones.
///
/// ```
/// # use pyrucast::atoms::{ElementType, Node};
/// # use pyrucast::containers::finite_element_space::FiniteElementSpace;
/// # use pyrucast::containers::mesh::{Mesh, SubMesh};
/// # use pyrucast::coords::Coords;
/// # use pyrucast::handle::Handle;
/// # use pyrucast::models::relations::Relations;
/// # use pyrucast::models::symmetry::MaterialSymmetry;
/// # use pyrucast::models::RelationSense;
/// # use pyrucast::ops::{mesh, model};
/// # let coords = Handle::new(Coords::new(2)?);
/// # let n: Vec<Node> = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]
/// #     .iter().map(|p| Node::create_in(coords.clone(), p).unwrap()).collect();
/// # let mut sm = SubMesh::new(coords.clone(), ElementType::TRI3);
/// # sm.add_cell(&[n[0].id(), n[1].id(), n[2].id()])?;
/// # let fes = FiniteElementSpace::lagrange1(&Mesh::from_submesh(sm))?;
/// # let target = model::heat_conduction(&fes, MaterialSymmetry::Isotropic)?;
/// # let (a, b) = (mesh::poi1_from_nodes(&n[..1])?, mesh::poi1_from_nodes(&n[1..2])?);
/// // "Both nodes have the same temperature": one relation, two terms, and
/// // one multiplier node of its own.
/// let r = Relations::mpc(&[(&a, "T", 1.0), (&b, "T", -1.0)], &target, RelationSense::Equality)?;
/// assert_eq!(r.relation_count(), 1);
/// assert_eq!(r.relation(0).len(), 2);
/// assert_eq!(r.multiplier_mesh().cell_count(), 1);
/// # Ok::<(), pyrucast::PyrucastError>(())
/// ```
#[derive(Serialize, Deserialize)]
pub struct Relations {
    /// The `(primal, dual)` pairs the terms constrain.
    components: Vec<(String, String)>,
    /// Relation `r`, held by the `r`-th node of `multipliers`, is
    /// `terms[offsets[r]..offsets[r + 1]]`.
    offsets: Vec<usize>,
    /// The terms of every relation, relation after relation.
    terms: Vec<Term>,
    /// One multiplier node per relation, in the order of the relations: the
    /// rows of `C`.
    multipliers: Handle<SubMesh>,
    /// For each component, the POI1 zone of the nodes its terms cite: the
    /// columns of its `C` block. Components citing the same nodes share one.
    columns: Vec<Handle<SubMesh>>,
    /// `=`, `≥` or `≤`, the same for every relation.
    sense: RelationSense,
    /// The nature of the physics every term constrains; `None` across two.
    target_physics: Option<Physics>,
}

impl Relations {
    /// The relations `terms[offsets[r]..offsets[r + 1]]`, each held by the
    /// `r`-th node of `multipliers`, which the caller makes: a contact keeps
    /// its own from one pairing to the next.
    ///
    /// Panics when `offsets` does not hold one bound more than there are
    /// multiplier nodes: a mistake of the builder, not of its caller.
    pub(crate) fn new(
        components: Vec<(String, String)>,
        offsets: Vec<usize>,
        terms: Vec<Term>,
        multipliers: Handle<SubMesh>,
        sense: RelationSense,
        target_physics: Option<Physics>,
    ) -> Self {
        let coords = {
            let m = multipliers.read();
            assert_eq!(
                offsets.len(),
                m.cell_count() + 1,
                "one multiplier node per relation"
            );
            m.coords()
        };
        // The nodes each component cites, in one pass over the terms, each
        // list sized first.
        let mut counts = vec![0; components.len()];
        for t in &terms {
            counts[t.component] += 1;
        }
        let mut cited: Vec<Vec<NodeId>> = counts.into_iter().map(Vec::with_capacity).collect();
        for t in &terms {
            cited[t.component].push(t.node);
        }
        let mut columns: Vec<Handle<SubMesh>> = Vec::with_capacity(components.len());
        for mut nodes in cited {
            // A block support lists each node once.
            nodes.sort_unstable();
            nodes.dedup();
            let shared = columns
                .iter()
                .find(|zone| zone.read().connectivity() == nodes.as_slice())
                .cloned();
            columns.push(shared.unwrap_or_else(|| {
                Handle::new(
                    SubMesh::poi1_from_node_ids(coords.clone(), &nodes)
                        .expect("the terms cite nodes of the multipliers' Coords"),
                )
            }));
        }
        // Its own zones, indexed by its terms: sealed from the start.
        for zone in columns.iter().chain([&multipliers]) {
            SubMesh::seal(zone);
        }
        Self {
            components,
            offsets,
            terms,
            multipliers,
            columns,
            sense,
            target_physics,
        }
    }

    /// The number of relations, one per multiplier node.
    ///
    /// ```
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
    /// // The triangle holds three nodes: three relations.
    /// let held = Relations::dirichlet(&body, &target, "T", RelationSense::Equality)?;
    /// assert_eq!(held.relation_count(), 3);
    /// # Ok::<(), pyrucast::PyrucastError>(())
    /// ```
    pub fn relation_count(&self) -> usize {
        self.offsets.len() - 1
    }

    /// The terms of relation `r`, held by the `r`-th node of
    /// [`multiplier_mesh`](Self::multiplier_mesh): the index
    /// [`constraint_rhs_by_index`](crate::containers::model::SubModel::constraint_rhs_by_index)
    /// takes.
    ///
    /// Panics when `r` is not below [`relation_count`](Self::relation_count).
    ///
    /// ```
    /// # use pyrucast::atoms::{ElementType, Node};
    /// # use pyrucast::containers::finite_element_space::FiniteElementSpace;
    /// # use pyrucast::containers::mesh::{Mesh, SubMesh};
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # use pyrucast::models::relations::Relations;
    /// # use pyrucast::models::symmetry::MaterialSymmetry;
    /// # use pyrucast::models::RelationSense;
    /// # use pyrucast::ops::{mesh, model};
    /// # let coords = Handle::new(Coords::new(2)?);
    /// # let n: Vec<Node> = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]
    /// #     .iter().map(|p| Node::create_in(coords.clone(), p).unwrap()).collect();
    /// # let mut sm = SubMesh::new(coords.clone(), ElementType::TRI3);
    /// # sm.add_cell(&[n[0].id(), n[1].id(), n[2].id()])?;
    /// # let fes = FiniteElementSpace::lagrange1(&Mesh::from_submesh(sm))?;
    /// # let target = model::heat_conduction(&fes, MaterialSymmetry::Isotropic)?;
    /// # let (a, b) = (mesh::poi1_from_nodes(&n[..1])?, mesh::poi1_from_nodes(&n[1..2])?);
    /// let r = Relations::mpc(&[(&a, "T", 2.0), (&b, "T", -3.0)], &target, RelationSense::Equality)?;
    /// // The terms in the order they were given.
    /// let coefficients: Vec<f64> = r.relation(0).iter().map(|t| t.coefficient).collect();
    /// assert_eq!(coefficients, [2.0, -3.0]);
    /// # Ok::<(), pyrucast::PyrucastError>(())
    /// ```
    pub fn relation(&self, r: usize) -> &[Term] {
        &self.terms[self.offsets[r]..self.offsets[r + 1]]
    }

    /// The `(primal, dual)` pairs the terms constrain, in the order
    /// [`Term::component`] indexes them.
    ///
    /// ```
    /// # use pyrucast::atoms::{ElementType, Node};
    /// # use pyrucast::containers::finite_element_space::FiniteElementSpace;
    /// # use pyrucast::containers::mesh::{Mesh, SubMesh};
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # use pyrucast::models::relations::Relations;
    /// # use pyrucast::models::symmetry::MaterialSymmetry;
    /// # use pyrucast::models::RelationSense;
    /// # use pyrucast::ops::{mesh, model};
    /// # let coords = Handle::new(Coords::new(2)?);
    /// # let n: Vec<Node> = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]
    /// #     .iter().map(|p| Node::create_in(coords.clone(), p).unwrap()).collect();
    /// # let mut sm = SubMesh::new(coords.clone(), ElementType::TRI3);
    /// # sm.add_cell(&[n[0].id(), n[1].id(), n[2].id()])?;
    /// # let fes = FiniteElementSpace::lagrange1(&Mesh::from_submesh(sm))?;
    /// # let target = model::heat_conduction(&fes, MaterialSymmetry::Isotropic)?;
    /// let held = Relations::dirichlet(&mesh::poi1_from_nodes(&n[..1])?, &target, "T",
    ///     RelationSense::Equality)?;
    /// // The dual is read from the model the relation acts on.
    /// assert_eq!(held.components(), &[("T".to_string(), "q".to_string())]);
    /// # Ok::<(), pyrucast::PyrucastError>(())
    /// ```
    pub fn components(&self) -> &[(String, String)] {
        &self.components
    }

    /// The POI1 mesh of the multiplier nodes, one per relation, in the order
    /// of the relations. Its single zone is shared, not copied: the load
    /// holding the right-hand sides is built on it.
    ///
    /// ```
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
    /// let held = Relations::dirichlet(&body, &target, "T", RelationSense::Equality)?;
    /// let m = held.multiplier_mesh();
    /// // One zone, of three new nodes, sealed.
    /// assert_eq!((m.len(), m.cell_count()), (1, 3));
    /// assert!(m.get(0)?.read().is_sealed());
    /// # use pyrucast::aggregate::Aggregate;
    /// # Ok::<(), pyrucast::PyrucastError>(())
    /// ```
    pub fn multiplier_mesh(&self) -> Mesh {
        Mesh::from_zone(self.multipliers.clone())
    }

    /// The zone of the multiplier nodes, for the readers of the crate.
    pub(crate) fn multipliers(&self) -> &Handle<SubMesh> {
        &self.multipliers
    }

    /// The `C` / `Cᵀ` pair of each component, each built in one go from its
    /// local triplets, as the assembler builds its blocks.
    ///
    /// - **`C`**: rows `(multiplier, IMPOSED)`, columns `(node, primal)`. It
    ///   carries the sense of the relations, which the solver reads.
    /// - **`Cᵀ`**: rows `(node, dual)`, columns `(multiplier, MULTIPLIER)`:
    ///   the force `aₖ · λ` in the dual row.
    pub(crate) fn blocks(&self) -> Vec<SubMatrix> {
        let n_rows = self.relation_count();
        // The triplets of every component in one pass over the terms, sized
        // first: one variable per side, so the row is the relation's index and
        // the column the node's rank in the component's zone.
        let (triplets, shapes) = {
            let m = self.multipliers.read();
            // Two components may share a zone: two read guards on one object,
            // which the lock allows (see `handle.rs`, Concurrency).
            let columns: Vec<ReadGuard<SubMesh>> =
                self.columns.iter().map(|zone| zone.read()).collect();
            let ranks: Vec<&HashMap<NodeId, usize>> =
                columns.iter().map(|s| s.node_index()).collect();
            let mut counts = vec![0; self.components.len()];
            for t in &self.terms {
                counts[t.component] += 1;
            }
            let mut triplets: Vec<(Vec<usize>, Vec<usize>, Vec<f64>)> = counts
                .into_iter()
                .map(|n| {
                    (
                        Vec::with_capacity(n),
                        Vec::with_capacity(n),
                        Vec::with_capacity(n),
                    )
                })
                .collect();
            for r in 0..n_rows {
                for t in self.relation(r) {
                    let (rows, cols, values) = &mut triplets[t.component];
                    rows.push(r);
                    cols.push(ranks[t.component][&t.node]);
                    values.push(t.coefficient);
                }
            }
            // Neither block is symmetric alone; the pair is, under one
            // identity. It folds in both zones and both names: another
            // component differs by its names, another sub-model by its
            // multiplier nodes.
            let rows_hash = hash_nodes(FNV_SEED, m.connectivity());
            let shapes: Vec<_> = self
                .components
                .iter()
                .zip(&columns)
                .map(|((primal, dual), s)| {
                    let h = hash_nodes(rows_hash, s.connectivity());
                    let (id_c, id_ct) = mint_pair(hash_name(hash_name(h, primal), dual));
                    (s.connectivity().len(), id_c, id_ct)
                })
                .collect();
            (triplets, shapes)
        };
        // The guards are released: `from_coo` reads the zones again.
        let mut blocks = Vec::with_capacity(2 * self.components.len());
        for ((((primal, dual), columns), (rows, cols, values)), (n_cols, id_c, id_ct)) in self
            .components
            .iter()
            .zip(&self.columns)
            .zip(triplets)
            .zip(shapes)
        {
            let c = CooMatrix::try_from_triplets(
                n_rows,
                n_cols,
                rows.clone(),
                cols.clone(),
                values.clone(),
            )
            .expect(BLOCK);
            let ct = CooMatrix::try_from_triplets(n_cols, n_rows, cols, rows, values).expect(BLOCK);
            let mut c = SubMatrix::from_coo(
                self.multipliers.clone(),
                columns.clone(),
                vec![IMPOSED.into()],
                vec![primal.clone()],
                DofOrdering::NodesThenVars,
                Symmetry::Half(id_c),
                c,
            )
            .expect(BLOCK);
            c.set_row_sense(self.sense);
            let ct = SubMatrix::from_coo(
                columns.clone(),
                self.multipliers.clone(),
                vec![dual.clone()],
                vec![MULTIPLIER.into()],
                DofOrdering::NodesThenVars,
                Symmetry::Half(id_ct),
                ct,
            )
            .expect(BLOCK);
            blocks.extend([c, ct]);
        }
        blocks
    }

    /// The internal side of the relations at `solution`: the force `Cᵀ λ` on
    /// the constrained nodes — the opposite of the **reaction**, term `k` of a
    /// relation carrying `aₖ · λ` into the dual row of its own variable — and
    /// `C·u` on each relation's own row, the half of `C·u = g` whose other
    /// half, `g`, is on the external side.
    ///
    /// The multiplier alone does not give the force. For a Dirichlet, a single
    /// term of coefficient 1, λ *is* the nodal force; for a relation with
    /// several terms, λ is **one scalar** and the force is `aₖ·λ`, node by node.
    ///
    /// The field lies on the zones of the relations: the duals of the
    /// components on their zones of columns, `imposed` on the multiplier
    /// nodes. A value the solution lacks — a residual asked before anything is
    /// solved — reads zero.
    pub(crate) fn internal_forces(&self, solution: &NodeField) -> NodeField {
        let n_components = self.components.len();
        let (force, cu) = {
            let view = solution.view();
            // The names resolved once: each component's primal, then λ.
            let mut wanted: Vec<String> = self
                .components
                .iter()
                .map(|(primal, _)| primal.clone())
                .collect();
            wanted.push(MULTIPLIER.into());
            let reads = view.resolve_reads(&wanted);
            let m = self.multipliers.read();
            let columns: Vec<ReadGuard<SubMesh>> =
                self.columns.iter().map(|zone| zone.read()).collect();
            let ranks: Vec<&HashMap<NodeId, usize>> =
                columns.iter().map(|s| s.node_index()).collect();
            // `u` read once per node of each zone, not once per term.
            let u: Vec<Vec<f64>> = columns
                .iter()
                .enumerate()
                .map(|(k, s)| {
                    s.connectivity()
                        .iter()
                        .map(|&node| view.value_at_slot(node, k, &reads).unwrap_or(0.0))
                        .collect()
                })
                .collect();
            let mut force: Vec<Vec<f64>> = u.iter().map(|uk| vec![0.0; uk.len()]).collect();
            let mut cu = Vec::with_capacity(m.connectivity().len());
            for (r, &multiplier) in m.connectivity().iter().enumerate() {
                let lambda = view
                    .value_at_slot(multiplier, n_components, &reads)
                    .unwrap_or(0.0);
                let mut row = 0.0;
                for t in self.relation(r) {
                    let col = ranks[t.component][&t.node];
                    force[t.component][col] += t.coefficient * lambda;
                    row += t.coefficient * u[t.component][col];
                }
                cu.push(row);
            }
            (force, cu)
        };
        // The guards are released: a field on a zone reads its companion
        // again. One field zone per zone of columns, holding the duals of the
        // components that share it, node by node.
        let mut field = NodeField::from_sub(
            SubNodeField::from_values(&self.multipliers, vec![IMPOSED.into()], cu)
                .expect("one value per multiplier node"),
        );
        for (k, zone) in self.columns.iter().enumerate() {
            if self.columns[..k].iter().any(|z| z.same_object(zone)) {
                continue;
            }
            let on_zone: Vec<usize> = (k..n_components)
                .filter(|&j| self.columns[j].same_object(zone))
                .collect();
            let mut flat = vec![0.0; force[k].len() * on_zone.len()];
            for (slot, &j) in on_zone.iter().enumerate() {
                for (node, &f) in force[j].iter().enumerate() {
                    flat[node * on_zone.len() + slot] = f;
                }
            }
            let duals = on_zone
                .iter()
                .map(|&j| self.components[j].1.clone())
                .collect();
            field
                .add_sub(Handle::new(
                    SubNodeField::from_values(zone, duals, flat)
                        .expect("one value per node and dual"),
                ))
                .expect("the zones of the relations share one Coords");
        }
        field
    }
}

impl SubModelKind for Relations {
    fn primal_vars(&self) -> Vec<String> {
        vec![MULTIPLIER.to_string()]
    }

    fn dual_vars(&self) -> Vec<String> {
        vec![IMPOSED.to_string()]
    }

    fn relations(&self) -> Option<&Relations> {
        Some(self)
    }

    fn physics(&self) -> &'static [Physics] {
        constraint_physics(self.target_physics)
    }

    fn label(&self) -> &'static str {
        "Relations"
    }

    fn display(&self) -> String {
        format!(
            "SubModel<Relations>: {} relation(s), {} term(s)",
            self.relation_count(),
            self.terms.len()
        )
    }

    fn render(&self, _opts: &DumpOptions) -> String {
        let mut out = format!(
            "SubModel<Relations>\n  primal var(s): {MULTIPLIER} (multiplier)\n  dual var(s):   \
             {IMPOSED} (imposed value / g)\n  sense: {}\n  relations: {}\n  terms: {}\n  \
             components:",
            self.sense,
            self.relation_count(),
            self.terms.len()
        );
        for (primal, dual) in &self.components {
            out.push_str(&format!("\n    {primal} (dual {dual})"));
        }
        out
    }
}
