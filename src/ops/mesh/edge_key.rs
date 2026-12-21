//! The undirected edge key: the two node ids of an edge, sorted so an edge
//! and its reverse share one key.
//!
//! Three users need that canonical pair, each for its own reason.
//! [`skin`](fn@super::skin) links the facets sharing an edge, to group them
//! into flat faces. [`border`](fn@super::border) counts the cells on each edge:
//! an interior edge has two and cancels, a border edge has only one. The quadratic
//! promotion of [`to_quadratic`](fn@super::to_quadratic) keys its midpoint table,
//! so all the cells sharing an edge use the same midpoint node.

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
