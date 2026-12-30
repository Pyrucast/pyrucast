//! Node-to-surface contact constraint via Lagrange multipliers — the
//! **unilateral** sibling of [`Relations::embedded`](crate::models::relations::Relations::embedded).
//!
//! A `Contact` sub-model prevents the nodes of a **slave** mesh from
//! penetrating a **master** surface mesh. Each slave node `s` is paired at
//! build time with its closest master facet
//! ([`project_points`](crate::ops::geom::project_points())): projection weights
//! `Nᵢ(ξ)`, unit facet normal `n` and initial signed gap `g₀`. Linearised
//! around the initial geometry (small displacements, fixed pairing and
//! normal), non-penetration reads, per slave node,
//!
//! ```text
//! g₀ + n·u(s) − Σᵢ Nᵢ(ξ)·n·u(masterᵢ) ≥ 0
//! ```
//!
//! i.e. one **unilateral relation** `Σ coeffs·u ≥ −g₀` per slave node, whose
//! multiplier is `λ ≤ 0`; the contact's **reaction**, `−Cᵀλ`, is `−λ·n` on
//! the slave, spread as `+λ·Nᵢ·n` on the master facet. The
//! model is solved by the active-set operator
//! [`solve`](crate::ops::solver::solve).
//!
//! # Orientation and right-hand side
//!
//! The master surface must be **consistently oriented** with its normal
//! pointing toward the slave body (see
//! [`project_points`](crate::ops::geom::project_points())): the initial gap `g₀`
//! is then positive when separated, negative when penetrating.
//!
//! The relation's right-hand side is `−g₀`, geometry the sub-model knows: it
//! carries it as a load, which
//! [`external_forces`](crate::ops::node_field::external_forces()) returns with
//! the other loads of the model, at each multiplier node's `imposed` slot.
//! Nobody computes it by hand, and nobody can forget it.
//!
//! # Smoothed normals
//!
//! The normal is the master facet's own, unless the contact is built with
//! `smooth_normals`: it is then smoothed at the master nodes — at each node,
//! the normalised sum of the unit normals of the facets around it, interpolated
//! between the nodes —, and each slave node is paired along it (see the
//! [projection](crate::ops::geom::project_points())'s module documentation).
//! That is the normal to take when flat facets cut a curved surface: the facet
//! normal tilts there by half the angle between two facets, and a slave node
//! facing a vertex would take one facet or the other by the order of the
//! cells. A true edge of the master, on the other hand, is rounded over a facet
//! on each side: there, the facet normal is the right one.
//!
//! # Variables
//!
//! One relation per slave node, each on a multiplier node of its own, with the
//! variable pair of every constraint relation:
//!
//! - [`MULTIPLIER`] — the primal on the multiplier node: the contact
//!   multiplier (`≤ 0` while touching, `0` when separated), whose opposite is
//!   the reaction's intensity;
//! - [`IMPOSED`] — the dual: the constraint row and the slot for the
//!   right-hand side `−g₀`.
//!
//! The relation couples the displacements of the mechanical target, one per
//! space dimension in ambient order — `u_x`, `u_y` (and `u_z` in 3-D), the
//! translations every mechanical model lists first —, each dual read from the
//! target: the normal couples them all in one scalar relation.

use crate::aggregate::Aggregate;
use crate::atoms::NodeId;
use crate::containers::field::SubField;
use crate::containers::finite_element_space::SubFiniteElementSpace;
use crate::containers::mesh::{Mesh, SubMesh};
use crate::containers::model::SubModel;
use crate::containers::node_field::{NodeField, SubNodeField};
use crate::error::{PyrucastError, Result};
use crate::handle::Handle;
use crate::models::relations::{Relations, Term};
use crate::models::tensor::primal_name;
use crate::models::transfer::component_of;
use crate::models::Load;
use crate::models::{Physics, RelationSense, SubModelKind, IMPOSED, MULTIPLIER};
use crate::ops::geom::project_points_at;
use crate::ops::mesh::barycenter;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

/// Node-to-surface contact constraint (frictionless, small displacements).
///
/// See the module documentation. Built by pairing each slave node with its
/// closest master facet once, at construction; the pairing, the normal and the
/// weights are then **fixed** (linearised contact), until
/// [`update_contact`](crate::ops::model::update_contact()) pairs them again.
///
/// ```
/// # use pyrucast::aggregate::Aggregate;
/// # use pyrucast::atoms::{ElementType, Node};
/// # use pyrucast::containers::finite_element_space::FiniteElementSpace;
/// # use pyrucast::containers::mesh::{Mesh, SubMesh};
/// # use pyrucast::coords::Coords;
/// # use pyrucast::handle::Handle;
/// # use pyrucast::models::{Physics, RelationSense, SubModelKind};
/// # use pyrucast::ops::mesh;
/// # let coords = Handle::new(Coords::new(2).unwrap());
/// # let n: Vec<Node> = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]
/// #     .iter().map(|p| Node::create_in(coords.clone(), p).unwrap()).collect();
/// # let mut sm = SubMesh::new(coords.clone(), ElementType::TRI3);
/// # sm.add_cell(&[n[0].id(), n[1].id(), n[2].id()]).unwrap();
/// # let body = Mesh::from_submesh(sm);
/// # use pyrucast::models::contact::Contact;
/// # let mut facet = SubMesh::new(coords.clone(), ElementType::SEG2);
/// # facet.add_cell(&[n[0].id(), n[1].id()])?;
/// # let master = Mesh::from_submesh(facet);
/// # let slave = mesh::poi1_from_nodes(&n[2..3])?;
/// // One **unilateral** relation per slave node, paired at construction with
/// // its nearest master facet.
/// # let target = pyrucast::ops::model::elasticity(
/// #     &FiniteElementSpace::lagrange1(&body)?,
/// #     pyrucast::models::tensor::Kinematics::PlaneStress,
/// #     pyrucast::models::symmetry::MaterialSymmetry::Isotropic,
/// #     pyrucast::ops::element_field::StrainMeasure::Linear)?;
/// let c = Contact::new(&slave, &master, &target, false)?;
/// assert_eq!(c.relations().unwrap().relation_count(), 1);
/// assert_eq!(c.gaps().len(), 1);
/// # Ok::<(), pyrucast::PyrucastError>(())
/// ```
#[derive(Serialize, Deserialize)]
pub struct Contact {
    /// The slave nodes, one per relation, in the order of the multipliers: a
    /// POI1 zone of their ids, its own and sealed, paired again at each
    /// update.
    slaves: Handle<SubMesh>,
    /// The zones of the oriented master surface, sealed and kept to pair the
    /// slaves again ([`update_contact`](crate::ops::model::update_contact())).
    masters: Vec<Handle<SubMesh>>,
    /// Whether the normal is smoothed at the master nodes rather than the
    /// facet's own — kept to pair the slaves again the same way.
    smooth_normals: bool,
    /// The gap of each pairing, measured on the positions at rest: `−g` is the
    /// right-hand side of its relation.
    gaps: Vec<f64>,
    /// One relation per slave node, `n · (u_s − Σ Nᵢ u_mᵢ) ≥ −g`, on the
    /// displacements in ambient order (one component per space dimension).
    relations: Relations,
}

impl Contact {
    /// Build a contact constraint preventing the nodes of `slave` from
    /// penetrating the oriented `master` surface, coupling the displacements
    /// of `target` — `u_x`, `u_y` (and `u_z` in 3-D), one per space dimension;
    /// the dual row each reaction lands in is read from `target`
    /// ([`Model::dual_of`](crate::containers::model::Model::dual_of)).
    ///
    /// Each relation — one per slave node — gets a multiplier node of its own,
    /// minted beside its slave node. `smooth_normals` directs each relation
    /// along the normal smoothed at the master nodes rather than the facet's
    /// own (see the module documentation); the Python face defaults it to
    /// `False`. The zones of `master` are sealed:
    /// [`update_contact`](crate::ops::model::update_contact()) reads them
    /// again, and a cell added afterwards would change the pairing without a
    /// word.
    ///
    /// # Errors
    ///
    /// - `target` has no displacement of the space (`u_z` in 3-D, say);
    /// - `slave` and `master` do not share a `Coords`, or `slave` carries no
    ///   node;
    /// - the meshes do not live in 2-D or 3-D;
    /// - `master` is not a surface mesh (facet dim ≠ `sdim − 1`), or is empty;
    /// - a master facet is degenerate, or — the normals smoothed — two facets
    ///   around a master node face opposite ways.
    ///
    /// ```
    /// # use pyrucast::aggregate::Aggregate;
    /// # use pyrucast::atoms::{ElementType, Node};
    /// # use pyrucast::containers::finite_element_space::FiniteElementSpace;
    /// # use pyrucast::containers::mesh::{Mesh, SubMesh};
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # use pyrucast::models::{Physics, RelationSense, SubModelKind};
    /// # use pyrucast::ops::mesh;
    /// # let coords = Handle::new(Coords::new(2).unwrap());
    /// # let n: Vec<Node> = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]
    /// #     .iter().map(|p| Node::create_in(coords.clone(), p).unwrap()).collect();
    /// # let mut sm = SubMesh::new(coords.clone(), ElementType::TRI3);
    /// # sm.add_cell(&[n[0].id(), n[1].id(), n[2].id()]).unwrap();
    /// # let body = Mesh::from_submesh(sm);
    /// # use pyrucast::models::contact::Contact;
    /// # let mut facet = SubMesh::new(coords.clone(), ElementType::SEG2);
    /// # facet.add_cell(&[n[0].id(), n[1].id()])?;
    /// # let master = Mesh::from_submesh(facet);
    /// # let slave = mesh::poi1_from_nodes(&n[2..3])?;
    /// // One **unilateral** relation per slave node, paired at construction with
    /// // its nearest master facet.
    /// # let target = pyrucast::ops::model::elasticity(
    /// #     &FiniteElementSpace::lagrange1(&body)?,
    /// #     pyrucast::models::tensor::Kinematics::PlaneStress,
    /// #     pyrucast::models::symmetry::MaterialSymmetry::Isotropic,
    /// #     pyrucast::ops::element_field::StrainMeasure::Linear)?;
    /// let c = Contact::new(&slave, &master, &target, false)?;
    /// assert_eq!(c.relations().unwrap().relation_count(), 1);
    /// assert_eq!(c.gaps().len(), 1);
    /// // A constraint on the mechanics, which `filter(Physics::Contact)` finds.
    /// assert_eq!(c.physics(), &[Physics::Constraint, Physics::Mechanical, Physics::Contact]);
    /// # Ok::<(), pyrucast::PyrucastError>(())
    /// ```
    pub fn new(
        slave: &Mesh,
        master: &Mesh,
        target: &crate::containers::model::Model,
        smooth_normals: bool,
    ) -> Result<Self> {
        // Slave and master must live in the same Coords (node ids are relative).
        let coords = slave.coords()?;
        if !coords.same_object(&master.coords()?) {
            return Err(PyrucastError::Message(
                "Contact: slave and master meshes must share a Coords".into(),
            ));
        }
        let sdim = coords.read().dim() as usize;
        // The component names span three axes, and a contact masters the
        // surface of a 2-D or 3-D space: any other dimension is refused before
        // the components resolve.
        if !(2..=3).contains(&sdim) {
            return Err(PyrucastError::Message(format!(
                "Contact: the meshes must live in 2-D or 3-D, got dim={sdim}"
            )));
        }

        // The displacements the normal couples, one per space dimension in
        // ambient order: the translations every mechanical model lists first.
        // The dual row each reaction lands in is read from the target.
        let components = (0..sdim)
            .map(|axis| component_of("Contact", target, &primal_name(axis)))
            .collect::<Result<Vec<_>>>()?;

        if slave.cell_count() == 0 {
            return Err(PyrucastError::Message(
                "Contact: slave mesh carries no node".into(),
            ));
        }
        // Its distinct nodes, all zones together, in a zone of its own: one
        // relation per node.
        let slave_ids = slave
            .to_poi1()
            .consolidate()
            .unit()?
            .read()
            .connectivity()
            .to_vec();
        let slaves = SubMesh::seal(&Handle::new(SubMesh::poi1_from_node_ids(
            coords.clone(),
            &slave_ids,
        )?));

        // Each slave node paired with its closest master facet, on the
        // positions as they are. A collapsed facet is the caller's mesh, and an
        // error here.
        let (offsets, terms, gaps) =
            pair(&coords, &slave_ids, master, smooth_normals, &HashMap::new())?;
        if terms.iter().any(|t| !t.coefficient.is_finite()) {
            return Err(PyrucastError::Message(
                "Contact: a master facet is degenerate, or two facets around a master node \
                 face opposite ways (zero normal)"
                    .into(),
            ));
        }

        // Fresh multiplier nodes, colocated with the slave nodes.
        let multipliers = barycenter(&Mesh::from_zone(slaves.clone()))?.unit()?;
        // The master zones, sealed: `update_contact` pairs the slaves again
        // on them, and a cell added afterwards would change the pairing
        // without a word. The seal comes last, so that a build that failed
        // leaves the caller's mesh as it was.
        let masters: Vec<_> = master.items().iter().map(SubMesh::seal).collect();
        Ok(Self {
            slaves,
            masters,
            smooth_normals,
            gaps,
            relations: Relations::new(
                components,
                offsets,
                terms,
                multipliers,
                RelationSense::GreaterEqual,
                Some(Physics::Mechanical),
            ),
        })
    }

    /// The same contact paired again on the positions `X + u` — `X` the active
    /// configuration, `u` read in `displacement` on the contact's
    /// displacements, a node or a component it lacks reading zero. Slave and
    /// master meshes, **multiplier nodes** (so the unknowns `lambda` and the
    /// rows `imposed`) and displacements are kept; the relations and the gaps
    /// are recomputed. The gap is measured with the new pairing
    /// and normal on `X` (see [`pair`]), so that the relation is the gap
    /// linearised at `X + u`, written in total displacement. At `u = 0`, the
    /// construction again.
    ///
    /// The meshes were paired at construction, so nothing can fail here. A
    /// master facet collapsed by the displacement is not this
    /// function's to detect; its normal is non-finite.
    pub(crate) fn updated(&self, displacement: &NodeField) -> Self {
        // The guard is released before the pairing, which writes nothing but
        // reads the same zones.
        let (coords, slave_ids) = {
            let slaves = self.slaves.read();
            (slaves.coords(), slaves.connectivity().to_vec())
        };
        // `u` at every node a pairing may reach — the slaves and every master
        // node — read once, before the projection: the displacement through a
        // view of it, its guards held for the reading, and the master zones
        // under their read guards, their connectivity borrowed in place. All
        // released before the pairing, which takes its own.
        let components = self.relations.components();
        let mut displaced: HashMap<NodeId, [f64; 3]> = HashMap::new();
        {
            let view = displacement.view();
            // The names resolved once: one slot per displacement component.
            let primals: Vec<String> = components
                .iter()
                .map(|(primal, _)| primal.clone())
                .collect();
            let reads = view.resolve_reads(&primals);
            let guards: Vec<_> = self.masters.iter().map(Handle::read).collect();
            for &node in slave_ids
                .iter()
                .chain(guards.iter().flat_map(|g| g.connectivity()))
            {
                if displaced.contains_key(&node) {
                    continue;
                }
                let mut u = [0.0; 3];
                let mut moved = false;
                for (slot, value) in u.iter_mut().enumerate().take(components.len()) {
                    *value = view.value_at_slot(node, slot, &reads).unwrap_or(0.0);
                    moved |= *value != 0.0;
                }
                if moved {
                    displaced.insert(node, u);
                }
            }
        }
        let (offsets, terms, gaps) = pair(
            &coords,
            &slave_ids,
            &Mesh::from_zones(self.masters.clone()),
            self.smooth_normals,
            &displaced,
        )
        .expect("the slave and master meshes were paired at construction");
        Self {
            slaves: self.slaves.clone(),
            masters: self.masters.clone(),
            smooth_normals: self.smooth_normals,
            gaps,
            // The same multiplier nodes: the same unknowns.
            relations: Relations::new(
                components.to_vec(),
                offsets,
                terms,
                self.relations.multipliers().clone(),
                RelationSense::GreaterEqual,
                Some(Physics::Mechanical),
            ),
        }
    }

    /// The initial signed gaps `g₀`, one per relation (slave node), in relation
    /// order — positive when separated, negative when penetrating. The
    /// relation's right-hand side is `−g₀`, the load the contact carries
    /// ([`external_forces`](crate::ops::node_field::external_forces())).
    ///
    /// ```
    /// # use pyrucast::aggregate::Aggregate;
    /// # use pyrucast::atoms::{ElementType, Node};
    /// # use pyrucast::containers::finite_element_space::FiniteElementSpace;
    /// # use pyrucast::containers::mesh::{Mesh, SubMesh};
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # use pyrucast::models::{Physics, RelationSense, SubModelKind};
    /// # use pyrucast::ops::mesh;
    /// # let coords = Handle::new(Coords::new(2).unwrap());
    /// # let n: Vec<Node> = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]
    /// #     .iter().map(|p| Node::create_in(coords.clone(), p).unwrap()).collect();
    /// # let mut sm = SubMesh::new(coords.clone(), ElementType::TRI3);
    /// # sm.add_cell(&[n[0].id(), n[1].id(), n[2].id()]).unwrap();
    /// # let body = Mesh::from_submesh(sm);
    /// # use pyrucast::models::contact::Contact;
    /// # let mut facet = SubMesh::new(coords.clone(), ElementType::SEG2);
    /// # facet.add_cell(&[n[0].id(), n[1].id()])?;
    /// # let master = Mesh::from_submesh(facet);
    /// # let slave = mesh::poi1_from_nodes(&n[2..3])?;
    /// // One **unilateral** relation per slave node, paired at construction with
    /// // its nearest master facet.
    /// # let target = pyrucast::ops::model::elasticity(
    /// #     &FiniteElementSpace::lagrange1(&body)?,
    /// #     pyrucast::models::tensor::Kinematics::PlaneStress,
    /// #     pyrucast::models::symmetry::MaterialSymmetry::Isotropic,
    /// #     pyrucast::ops::element_field::StrainMeasure::Linear)?;
    /// let c = Contact::new(&slave, &master, &target, false)?;
    /// // The facet n₀ → n₁ faces down, away from the slave node 1 above it:
    /// // the gap is negative, a penetration.
    /// assert_eq!(c.gaps(), &[-1.0]);
    /// # Ok::<(), pyrucast::PyrucastError>(())
    /// ```
    pub fn gaps(&self) -> &[f64] {
        &self.gaps
    }
}

impl SubModelKind for Contact {
    fn primal_vars(&self) -> Vec<String> {
        vec![MULTIPLIER.to_string()]
    }

    fn dual_vars(&self) -> Vec<String> {
        vec![IMPOSED.to_string()]
    }

    fn relations(&self) -> Option<&Relations> {
        Some(&self.relations)
    }

    /// Its right-hand side: `−g` at each relation's multiplier node, component
    /// `imposed` — the gap is geometry this sub-model knows, so it carries it as
    /// a load rather than leave it to be remembered.
    fn load(&self) -> Load {
        let mut gaps = SubNodeField::from_poi1(self.relations.multipliers(), vec![IMPOSED.into()])
            .expect("the multipliers of a contact are a POI1 support");
        // The support's node order is the relations' order: a positional write.
        for (value, gap) in gaps.values_mut().iter_mut().zip(&self.gaps) {
            *value = -gap;
        }
        Load::Literal(NodeField::from_sub(gaps))
    }

    /// A constraint on the mechanics, and a contact.
    fn physics(&self) -> &'static [Physics] {
        &[Physics::Constraint, Physics::Mechanical, Physics::Contact]
    }

    /// No cells: the contact imposes relations, it integrates nothing.
    fn fespace(&self) -> Option<&Handle<SubFiniteElementSpace>> {
        None
    }

    fn laid_on(&self, _fespace: Handle<SubFiniteElementSpace>) -> Option<SubModel> {
        None
    }

    fn label(&self) -> &'static str {
        "Contact"
    }

    /// The slave nodes, the constrained components and the normal.
    fn detail(&self) -> String {
        let on: Vec<&str> = self
            .relations
            .components()
            .iter()
            .map(|(p, _)| p.as_str())
            .collect();
        let normal = if self.smooth_normals {
            "normal smoothed at the master nodes"
        } else {
            "the master facet's normal"
        };
        format!(
            "{} slave node(s), on {}, {normal}",
            self.gaps.len(),
            on.join(", ")
        )
    }
}

/// Each slave node paired with its closest master facet on the positions
/// `X + u` — `X` the active configuration, `u` given per node in `displaced`
/// (empty: the positions `X` themselves) —, along the normal smoothed at the
/// master nodes when `smooth_normals`. The gap is measured with that pairing
/// and that normal **on `X`**, `g̃ = n·(X_s − Σ Nᵢ X_mᵢ)`: then `g̃ + C·u` is
/// the gap of `X + u` to first order, the relation linearised there and written
/// in total displacement from `X`.
///
/// Returns the relations, one per slave node, as `(offsets, terms)` (see
/// [`Relations`]), and the gaps. The normal couples the displacements in
/// ambient order, component `k` along `nₖ`: `+nₖ` on the slave node, then
/// `−Nᵢ·nₖ` on each master node.
fn pair(
    coords: &Handle<crate::coords::Coords>,
    slave_ids: &[NodeId],
    master: &Mesh,
    smooth_normals: bool,
    displaced: &HashMap<NodeId, [f64; 3]>,
) -> Result<(Vec<usize>, Vec<Term>, Vec<f64>)> {
    let at = |c: &crate::coords::Coords, n: NodeId| -> Result<[f64; 3]> {
        let mut x = [0.0; 3];
        let p = c.position(n)?;
        x[..p.len()].copy_from_slice(p);
        if let Some(u) = displaced.get(&n) {
            for (xa, ua) in x.iter_mut().zip(u) {
                *xa += ua;
            }
        }
        Ok(x)
    };
    // The guard is released before the projection, which takes its own.
    let points: Vec<[f64; 3]> = {
        let c = coords.read();
        slave_ids
            .iter()
            .map(|&n| at(&c, n))
            .collect::<Result<_>>()?
    };
    let projections = project_points_at(master, &points, smooth_normals, at)?;
    let mut offsets = Vec::with_capacity(projections.len() + 1);
    offsets.push(0);
    // Sized first, as the relations keep it: per slave node and component,
    // `+nₖ` on the slave node, then `−Nᵢ·nₖ` on each master node.
    let n_terms = projections
        .iter()
        .map(|p| p.normal.len() * (1 + p.nodes.len()))
        .sum();
    let mut terms = Vec::with_capacity(n_terms);
    let mut gaps = Vec::with_capacity(projections.len());
    let c = coords.read();
    for (p, &s) in projections.into_iter().zip(slave_ids) {
        for (component, &n_k) in p.normal.iter().enumerate() {
            terms.push(Term {
                node: s,
                component,
                coefficient: n_k,
            });
            for (&node, &w) in p.nodes.iter().zip(&p.weights) {
                terms.push(Term {
                    node,
                    component,
                    coefficient: -w * n_k,
                });
            }
        }
        offsets.push(terms.len());
        gaps.push(if displaced.is_empty() {
            p.gap
        } else {
            // The gap of this pairing, on `X`.
            let x_s = c.position(s)?;
            let mut point = [0.0; 3];
            for (&n, &w) in p.nodes.iter().zip(&p.weights) {
                for (pa, xa) in point.iter_mut().zip(c.position(n)?) {
                    *pa += w * xa;
                }
            }
            (0..x_s.len())
                .map(|a| (x_s[a] - point[a]) * p.normal[a])
                .sum()
        });
    }
    Ok((offsets, terms, gaps))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::atoms::{ElementType, Node};
    use crate::containers::finite_element_space::FiniteElementSpace;
    use crate::coords::Coords;
    use crate::handle::Handle;
    use crate::models::symmetry::MaterialSymmetry;
    use crate::ops::element_field::StrainMeasure;

    #[test]
    fn relations_couple_all_components_through_the_normal() {
        // A master SEG2 from (0,0) to (2,0), normal (0,−1) (tangent +x), and a
        // slave node above its middle.
        let coords = Handle::new(Coords::new(2).unwrap());
        let a = Node::create_in(coords.clone(), &[0.0, 0.0]).unwrap();
        let b = Node::create_in(coords.clone(), &[2.0, 0.0]).unwrap();
        let mut facet = SubMesh::new(coords.clone(), ElementType::SEG2);
        facet.add_cell(&[a.id(), b.id()]).unwrap();
        let master = Mesh::from_submesh(facet);
        let s = Node::create_in(coords, &[0.5, 0.25]).unwrap();
        let slave = Mesh::from_submesh(SubMesh::poi1_from_nodes(&[s]).unwrap());
        // A bar on the master: a SEG2 in a plane is a manifold, not a solid,
        // and a structural physics is what lives there.
        let fes = FiniteElementSpace::lagrange1(&master).unwrap();
        let target = crate::ops::model::truss(&fes, StrainMeasure::Linear).unwrap();
        let contact = Contact::new(&slave, &master, &target, false).unwrap();

        let relations = &contact.relations;
        assert_eq!(relations.relation_count(), 1);
        // (1 slave + 2 master nodes) × 2 components.
        let rel = relations.relation(0);
        assert_eq!(rel.len(), 6);
        let on = |primal: &str| -> Vec<f64> {
            rel.iter()
                .filter(|t| relations.components()[t.component].0 == primal)
                .map(|t| t.coefficient)
                .collect()
        };
        // Normal (0,−1): u_x coefficients vanish, u_y are ∓.
        assert!(on("u_x").iter().map(|c| c.abs()).sum::<f64>() < 1e-12);
        let slave_y = on("u_y")
            .into_iter()
            .find(|&c| c < 0.0)
            .expect("slave term −1 on u_y");
        assert!((slave_y + 1.0).abs() < 1e-12);
        // Master weights sum to +1 on u_y (−(−1)·Nᵢ), gap = −0.25 (behind n).
        let master_y: f64 = on("u_y").into_iter().filter(|&c| c > 0.0).sum();
        assert!((master_y - 1.0).abs() < 1e-12);
        assert!((contact.gaps()[0] + 0.25).abs() < 1e-12);
    }

    #[test]
    fn contact_seals_the_master_zones() {
        // The target lives on its own bar mesh, so that the master facets are
        // sealed by the contact alone.
        let coords = Handle::new(Coords::new(2).unwrap());
        let a = Node::create_in(coords.clone(), &[0.0, 0.0]).unwrap();
        let b = Node::create_in(coords.clone(), &[2.0, 0.0]).unwrap();
        let mut facet = SubMesh::new(coords.clone(), ElementType::SEG2);
        facet.add_cell(&[a.id(), b.id()]).unwrap();
        let master = Mesh::from_submesh(facet);
        let s = Node::create_in(coords.clone(), &[0.5, 0.25]).unwrap();
        let slave = Mesh::from_submesh(SubMesh::poi1_from_nodes(std::slice::from_ref(&s)).unwrap());
        let mut bar = SubMesh::new(coords, ElementType::SEG2);
        bar.add_cell(&[a.id(), s.id()]).unwrap();
        let target = crate::ops::model::truss(
            &FiniteElementSpace::lagrange1(&Mesh::from_submesh(bar)).unwrap(),
            StrainMeasure::Linear,
        )
        .unwrap();

        let zone = master.get(0).unwrap();
        assert!(!zone.read().is_sealed());
        let _contact = Contact::new(&slave, &master, &target, false).unwrap();
        // The contact keeps the master zones to pair the slaves again: sealed,
        // so no cell can be added behind its back.
        assert!(zone.read().is_sealed());
        assert!(matches!(
            zone.write().add_cell(&[a.id(), b.id()]).unwrap_err(),
            PyrucastError::MeshSealed
        ));
    }

    /// A space above 3-D is refused before the components resolve: the primal
    /// names span three axes, and a 4-D target reads past their end. With a
    /// truss on the bar, `Contact::new` refuses the space with a message.
    #[test]
    fn contact_refuses_a_space_above_3d() {
        let coords = Handle::new(Coords::new(4).unwrap());
        let d = Node::create_in(coords.clone(), &[0.0, 0.0, 0.0, 0.0]).unwrap();
        let e = Node::create_in(coords.clone(), &[1.0, 0.0, 0.0, 0.0]).unwrap();
        let mut facet = SubMesh::new(coords.clone(), ElementType::SEG2);
        facet.add_cell(&[d.id(), e.id()]).unwrap();
        let master = Mesh::from_submesh(facet);
        let s = Node::create_in(coords, &[0.5, 0.1, 0.0, 0.0]).unwrap();
        let slave = Mesh::from_submesh(SubMesh::poi1_from_nodes(std::slice::from_ref(&s)).unwrap());
        // Heat conduction is scalar, so it builds in any space: it is the
        // contact guard that refuses the 4-D space, not the target.
        let fes = FiniteElementSpace::lagrange1(&master).unwrap();
        let target = crate::ops::model::heat_conduction(&fes, MaterialSymmetry::Isotropic).unwrap();

        let err = Contact::new(&slave, &master, &target, false)
            .err()
            .expect("a 4-D space is refused");
        assert!(err.to_string().contains("2-D or 3-D"));
    }

    /// A 1-D space is refused: a contact masters the surface of a 2-D or 3-D
    /// space, and a 1-D space has no such surface.
    #[test]
    fn contact_refuses_a_1d_space() {
        let coords = Handle::new(Coords::new(1).unwrap());
        let p = Node::create_in(coords.clone(), &[0.0]).unwrap();
        let q = Node::create_in(coords.clone(), &[1.0]).unwrap();
        let mut line = SubMesh::new(coords.clone(), ElementType::SEG2);
        line.add_cell(&[p.id(), q.id()]).unwrap();
        // Heat conduction is scalar, so it builds in 1-D; the contact refuses
        // the space before it reads the target.
        let fes = FiniteElementSpace::lagrange1(&Mesh::from_submesh(line)).unwrap();
        let target = crate::ops::model::heat_conduction(&fes, MaterialSymmetry::Isotropic).unwrap();
        let mut master = Mesh::from_submesh(SubMesh::new(coords.clone(), ElementType::POI1));
        master.add_cell(&[p.id()]).unwrap();
        let s = Node::create_in(coords, &[0.5]).unwrap();
        let slave = Mesh::from_submesh(SubMesh::poi1_from_nodes(std::slice::from_ref(&s)).unwrap());

        let err = Contact::new(&slave, &master, &target, false)
            .err()
            .expect("a 1-D space is refused");
        assert!(err.to_string().contains("2-D or 3-D"));
    }
}
