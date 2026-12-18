//! The undirected edge key shared by the boundary extractors.
//!
//! [`skin`](fn@super::skin) and [`border`](fn@super::border) both key their
//! edge tables by a pair of node ids: the pair must be the same for an edge
//! and its reverse, or interior edges would not cancel and the boundary
//! would not close.

use crate::atoms::NodeId;

/// Undirected edge key: the two node ids sorted, so an edge and its reverse
/// share the same key (adjacency is orientation-agnostic).
pub(crate) fn edge_key(u: NodeId, v: NodeId) -> (NodeId, NodeId) {
    if u.0 <= v.0 {
        (u, v)
    } else {
        (v, u)
    }
}
