//! Interior points parked as ranks, and the resolution that turns them back
//! into real node ids.
//!
//! Three materializers lay their connectivities out before the node cloud
//! exists: [`paving::materialize`](fn@crate::ops::mesh::paving::materialize),
//! on behalf of `pave_surface`, `grid_surface` and `grid_surface2`, and the
//! `materialize` of [`pave_volume`](fn@super::pave_volume) and
//! [`triangulate_surface`](fn@super::triangulate_surface). All park an
//! interior point as `RANK | rank`, the high bit tagging it, create the
//! whole cloud in one locked pass, and resolve every tagged slot against
//! the first id the pass handed out. The tag and its resolution live
//! together, so they cannot drift apart.

use crate::atoms::NodeId;

/// The high bit that tags a parked rank.
pub(crate) const RANK: u32 = 1 << 31;

/// Replace every tagged slot of `conn` with its real node id: the parked
/// points received consecutive ids starting at `first`, in the order they
/// were parked.
pub(crate) fn resolve_ranked(conn: &mut [NodeId], first: u32) {
    for slot in conn.iter_mut() {
        if slot.0 & RANK != 0 {
            *slot = NodeId(first + (slot.0 & !RANK));
        }
    }
}
