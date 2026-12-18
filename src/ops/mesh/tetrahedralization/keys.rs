//! The canonical order of a small tuple of node indices.
//!
//! Two traversals of the same triangle, or the same cell, sort to the same
//! tuple: that shared key is what lets the passes compare, store and dedup
//! facets and cells without caring about the order their vertices came in.

/// A triangle's vertices in canonical order — the key every traversal of the
/// same triangle shares.
pub fn triple_key(mut f: [u32; 3]) -> [u32; 3] {
    f.sort_unstable();
    f
}

/// A cell's vertices in canonical order — the key every order of the same
/// cell shares.
pub fn quad_key(mut v: [u32; 4]) -> [u32; 4] {
    v.sort_unstable();
    v
}
