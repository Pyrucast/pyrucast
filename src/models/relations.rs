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

use crate::atoms::NodeId;
use crate::containers::matrix::{hash_name, hash_nodes, mint_pair, FNV_SEED};
use crate::containers::matrix::{DofOrdering, SubMatrix, Symmetry};
use crate::containers::mesh::{Mesh, SubMesh};
use crate::dump::DumpOptions;
use crate::handle::Handle;
use crate::models::transfer::constraint_physics;
use crate::models::{Physics, RelationSense, SubModelKind, IMPOSED, MULTIPLIER};
use nalgebra_sparse::CooMatrix;
use serde::{Deserialize, Serialize};

/// The `expect` of a column zone: its nodes come from the terms.
const SAME_COORDS: &str = "the terms cite nodes of the multipliers' Coords";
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
        let mut columns: Vec<Handle<SubMesh>> = Vec::with_capacity(components.len());
        for k in 0..components.len() {
            let mut nodes: Vec<NodeId> = terms
                .iter()
                .filter(|t| t.component == k)
                .map(|t| t.node)
                .collect();
            // A block support lists each node once.
            nodes.sort_unstable();
            nodes.dedup();
            let shared = columns
                .iter()
                .find(|zone| zone.read().connectivity() == nodes.as_slice())
                .cloned();
            columns.push(shared.unwrap_or_else(|| {
                Handle::new(SubMesh::poi1_from_node_ids(coords.clone(), &nodes).expect(SAME_COORDS))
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

    /// `=`, `≥` or `≤`: the sense of every relation, which the solver reads
    /// in the `C` blocks.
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
    /// // `T ≥ g` at the node: solved by the active set.
    /// let floor = Relations::dirichlet(&mesh::poi1_from_nodes(&n[..1])?, &target, "T",
    ///     RelationSense::GreaterEqual)?;
    /// assert_eq!(floor.sense(), RelationSense::GreaterEqual);
    /// # Ok::<(), pyrucast::PyrucastError>(())
    /// ```
    pub fn sense(&self) -> RelationSense {
        self.sense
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
    ///   carries the [`sense`](Self::sense), which the solver reads.
    /// - **`Cᵀ`**: rows `(node, dual)`, columns `(multiplier, MULTIPLIER)`:
    ///   the force `aₖ · λ` in the dual row.
    pub(crate) fn blocks(&self) -> Vec<SubMatrix> {
        let mut blocks = Vec::with_capacity(2 * self.components.len());
        for (k, ((primal, dual), columns)) in self.components.iter().zip(&self.columns).enumerate()
        {
            let (c, ct, id_c, id_ct) = {
                let (m, s) = (self.multipliers.read(), columns.read());
                let (n_rows, n_cols) = (m.connectivity().len(), s.connectivity().len());
                let (mut c, mut ct) = (
                    CooMatrix::new(n_rows, n_cols),
                    CooMatrix::new(n_cols, n_rows),
                );
                // One variable per side: a local index is the node's rank in
                // its zone, and the row is the relation's own index.
                let index = s.node_index();
                for r in 0..n_rows {
                    for t in self.relation(r).iter().filter(|t| t.component == k) {
                        let col = index[&t.node];
                        c.push(r, col, t.coefficient);
                        ct.push(col, r, t.coefficient);
                    }
                }
                // Neither block is symmetric alone; the pair is, under one
                // identity. It folds in both zones and both names: another
                // component differs by its names, another sub-model by its
                // multiplier nodes.
                let h = hash_nodes(hash_nodes(FNV_SEED, m.connectivity()), s.connectivity());
                let (id_c, id_ct) = mint_pair(hash_name(hash_name(h, primal), dual));
                (c, ct, id_c, id_ct)
            };
            // The guards are released: `from_coo` reads the zones again.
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
