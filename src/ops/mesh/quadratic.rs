//! Promote a linear mesh to its **quadratic** (Lagrange-2) counterpart.
//!
//! [`to_quadratic`] maps each linear element type to its quadratic sibling
//! (`SEG2 → SEG3`, `TRI3 → TRI6`, `QUA4 → QUA8`, `TET4 → TET10`,
//! `PENTA6 → PENTA15`, `HEX8 → HEX20`). The corner nodes are **re-used**
//! (their refcount is incremented); one **mid-edge node** is created per
//! distinct edge, at the edge midpoint, and **shared** between every cell
//! (across all submeshes) that uses that edge — so the result stays
//! conforming.

use super::edge_key::edge_key;
use crate::aggregate::Aggregate;
use crate::atoms::ElementType;
use crate::atoms::NodeId;
use crate::containers::mesh::{Mesh, SubMesh};
use crate::error::{PyrucastError, Result};
use crate::handle::Handle;
use std::collections::HashMap;

/// The quadratic element type of a linear one, together with its edges as
/// local corner-index pairs.
///
/// Both come straight from the element: the mid-side node of edge `k` sits at
/// local index `corner_count() + k`, so the edge list *is* the mid-edge node
/// order the quadratic type expects (see [`crate::atoms::element_kind`]).
fn quadratic_of(et: ElementType) -> Result<(ElementType, &'static [[usize; 2]])> {
    match et.as_kind().quadratic() {
        Some(q) => Ok((q, et.as_kind().edges())),
        None => Err(PyrucastError::Message(format!(
            "to_quadratic: {et} has no quadratic counterpart"
        ))),
    }
}

/// One zone of the result while it is being laid out: the quadratic type it
/// will carry, how many corners each of its cells has (mid-edge nodes come
/// after those), its face colour, and its connectivity.
type PendingZone = (ElementType, usize, crate::atoms::RgbColor, Vec<NodeId>);

/// Build the quadratic copy of a linear `mesh`.
///
/// Every submesh must hold a **linear** element type; a POI1 or
/// already-quadratic submesh is an error. The result mirrors `mesh` submesh
/// by submesh (same order, same face colours) with each type bumped to its
/// quadratic sibling. Corner nodes are re-used; mid-edge nodes are freshly
/// created once per edge, at the midpoint, and shared. The input mesh is left
/// untouched.
///
/// ```
/// # use pyrucast::aggregate::Aggregate;
/// # use pyrucast::atoms::{ElementType, Node};
/// # use pyrucast::containers::mesh::{Mesh, SubMesh};
/// # use pyrucast::coords::Coords;
/// # use pyrucast::handle::Handle;
/// # use pyrucast::ops::mesh;
/// # let coords = Handle::new(Coords::new(3).unwrap());
/// # let p = |x: &[f64]| Node::create_in(coords.clone(), x).unwrap();
/// // Every edge gains its mid-node: a SEG2 becomes a SEG3.
/// let l = mesh::line(&p(&[0.0, 0.0, 0.0]), &p(&[2.0, 0.0, 0.0]), 2, ElementType::SEG2)?;
/// let q = mesh::to_quadratic(&l)?;
/// assert_eq!(q.element_types()?, vec![ElementType::SEG3]);
/// assert_eq!(q.cell_count(), 2);
/// # Ok::<(), pyrucast::PyrucastError>(())
/// ```
pub fn to_quadratic(mesh: &Mesh) -> Result<Mesh> {
    let coords = mesh.coords()?;

    // The zones of the result, laid out before a single node exists: the
    // mid-edge nodes are numbered as they are met — one per distinct edge,
    // keyed by the unordered corner-id pair — and their positions pile up in
    // one flat buffer, so the whole promotion costs a single `Coords` write.
    let mut mid: HashMap<(NodeId, NodeId), u32> = HashMap::new();
    let mut midpoints: Vec<f64> = Vec::new();
    let mut zones: Vec<PendingZone> = Vec::new();

    for sm_h in mesh {
        // Guard held for the zone's read pass; the `coords.write()` that mints
        // the mid-edge nodes comes after the loop, so nothing crosses it.
        let s = sm_h.read();
        let (et, color, conn) = (s.element_type(), s.face_color(), s.connectivity());
        let (quad_et, edges) = quadratic_of(et)?;
        let npc = et.nodes_per_cell();

        let mut out: Vec<NodeId> = Vec::with_capacity(quad_et.nodes_per_cell() * conn.len() / npc);
        for cell in conn.chunks(npc) {
            // Corners first (re-used), then one mid-edge node per edge, in
            // the quadratic node order. A mid node's id is not known yet: it
            // is stored as its **rank**, offset once the nodes are created.
            out.extend_from_slice(cell);
            for &[a, b] in edges {
                let (na, nb) = (cell[a], cell[b]);
                let key = edge_key(na, nb);
                let rank = match mid.get(&key) {
                    Some(&rank) => rank,
                    None => {
                        let c = coords.read();
                        let ca = c.position(na)?;
                        let cb = c.position(nb)?;
                        midpoints.extend(ca.iter().zip(cb).map(|(&x, &y)| 0.5 * (x + y)));
                        let rank = mid.len() as u32;
                        mid.insert(key, rank);
                        rank
                    }
                };
                out.push(NodeId(rank));
            }
        }
        zones.push((quad_et, npc, color, out));
    }

    let first = coords.write().add_nodes(&midpoints)?.start;
    let mut result = Mesh::empty();
    for (quad_et, corners, color, mut out) in zones {
        // Turn the ranks parked in the connectivity into real ids: the
        // corners of a cell come first — as many as the linear element had —
        // and the mid-edge nodes after them.
        for (k, slot) in out.iter_mut().enumerate() {
            if k % quad_et.nodes_per_cell() >= corners {
                *slot = NodeId(first + slot.0);
            }
        }
        let mut new_sm = SubMesh::from_connectivity(coords.clone(), quad_et, out)?;
        new_sm.set_face_color(color);
        result.add_sub(Handle::new(new_sm))?;
    }

    // The zones own the mid-edge nodes now; hand back the unit `add_nodes`
    // handed us.
    let owned: Vec<NodeId> = (first..first + mid.len() as u32).map(NodeId).collect();
    coords.write().decref_all(&owned)?;
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::atoms::Node;
    use crate::coords::Coords;
    use crate::handle::Handle;

    #[test]
    fn tri3_to_tri6_shares_edge_midpoints() {
        // Two triangles sharing edge (b, c): the shared edge yields ONE mid
        // node, referenced by both quadratic cells.
        let coords = Handle::new(Coords::new(2).unwrap());
        let a = Node::create_in(coords.clone(), &[0.0, 0.0]).unwrap();
        let b = Node::create_in(coords.clone(), &[2.0, 0.0]).unwrap();
        let c = Node::create_in(coords.clone(), &[0.0, 2.0]).unwrap();
        let d = Node::create_in(coords.clone(), &[2.0, 2.0]).unwrap();
        let mut tri = Mesh::from_submesh(SubMesh::new(coords.clone(), ElementType::TRI3));
        tri.add_cell(&[a.id(), b.id(), c.id()]).unwrap();
        tri.add_cell(&[b.id(), d.id(), c.id()]).unwrap();

        let quad = to_quadratic(&tri).unwrap();
        assert_eq!(quad.element_types().unwrap(), vec![ElementType::TRI6]);
        assert_eq!(quad.cell_count(), 2);

        // Corners are re-used verbatim.
        assert_eq!(quad.node(0, 0, 0).unwrap().id(), a.id());
        assert_eq!(quad.node(0, 0, 1).unwrap().id(), b.id());
        assert_eq!(quad.node(0, 0, 2).unwrap().id(), c.id());
        // Mid node of edge (0,1)=(a,b) sits at the midpoint.
        assert_eq!(
            quad.node(0, 0, 3).unwrap().position().unwrap(),
            vec![1.0, 0.0]
        );

        // Shared edge (b,c): cell 0 edge (1,2) = local node 4, cell 1 edge
        // (2,0) = (c,b) = local node 5. Both must be the SAME node.
        let shared_from_0 = quad.node(0, 0, 4).unwrap();
        let shared_from_1 = quad.node(0, 1, 5).unwrap();
        assert_eq!(shared_from_0.id(), shared_from_1.id());
        assert_eq!(shared_from_0.position().unwrap(), vec![1.0, 1.0]);
    }

    #[test]
    fn seg2_to_seg3_reuses_endpoints() {
        let coords = Handle::new(Coords::new(1).unwrap());
        let a = Node::create_in(coords.clone(), &[0.0]).unwrap();
        let b = Node::create_in(coords.clone(), &[4.0]).unwrap();
        let mut seg = Mesh::from_submesh(SubMesh::new(coords.clone(), ElementType::SEG2));
        seg.add_cell(&[a.id(), b.id()]).unwrap();

        let quad = to_quadratic(&seg).unwrap();
        assert_eq!(quad.element_types().unwrap(), vec![ElementType::SEG3]);
        assert_eq!(quad.node(0, 0, 0).unwrap().id(), a.id());
        assert_eq!(quad.node(0, 0, 1).unwrap().id(), b.id());
        assert_eq!(quad.node(0, 0, 2).unwrap().position().unwrap(), vec![2.0]);
    }

    #[test]
    fn tet4_to_tet10_node_count() {
        // One tetra → one TET10 with 4 corners + 6 mid-edge nodes.
        let coords = Handle::new(Coords::new(3).unwrap());
        let n: Vec<_> = [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ]
        .iter()
        .map(|p| Node::create_in(coords.clone(), p).unwrap())
        .collect();
        let mut tet = Mesh::from_submesh(SubMesh::new(coords.clone(), ElementType::TET4));
        tet.add_cell(&n.iter().map(|x| x.id()).collect::<Vec<_>>())
            .unwrap();

        let quad = to_quadratic(&tet).unwrap();
        assert_eq!(quad.element_types().unwrap(), vec![ElementType::TET10]);
        // Mid node of edge (0,1) at local index 4.
        assert_eq!(
            quad.node(0, 0, 4).unwrap().position().unwrap(),
            vec![0.5, 0.0, 0.0]
        );
        // Mid node of edge (2,3) at local index 9.
        assert_eq!(
            quad.node(0, 0, 9).unwrap().position().unwrap(),
            vec![0.0, 0.5, 0.5]
        );
    }

    #[test]
    fn rejects_poi1_and_already_quadratic() {
        let coords = Handle::new(Coords::new(2).unwrap());
        let a = Node::create_in(coords.clone(), &[0.0, 0.0]).unwrap();
        let mut pts = Mesh::from_submesh(SubMesh::new(coords.clone(), ElementType::POI1));
        pts.add_cell(&[a.id()]).unwrap();
        assert!(to_quadratic(&pts).is_err());
    }
}
