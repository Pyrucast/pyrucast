//! Interior points parked as ranks, and the resolution that turns them back
//! into real node ids.
//!
//! Two materializers lay their connectivities out before the node cloud
//! exists: [`paving::materialize`](fn@crate::ops::mesh::paving::materialize),
//! on behalf of `pave_surface`, `grid_surface` and `grid_surface2`, and
//! [`triangulate_surface`](fn@super::triangulate_surface). Both park an
//! interior point as `RANK | rank`, the high bit tagging it, create the
//! whole cloud in one locked pass, and resolve every tagged slot against
//! the first id the pass handed out. The scheme is one copy, so the tag
//! cannot drift from the resolution.

use crate::atoms::NodeId;

/// The high bit that tags a parked rank.
pub(crate) const RANK: u32 = 1 << 31;

/// Replace every tagged slot of `conn` with its real node id: the cloud
/// handed out the parked points starting at `first`, in park order.
pub(crate) fn resolve_ranked(conn: &mut [NodeId], first: u32) {
    for slot in conn.iter_mut() {
        if slot.0 & RANK != 0 {
            *slot = NodeId(first + (slot.0 & !RANK));
        }
    }
}
