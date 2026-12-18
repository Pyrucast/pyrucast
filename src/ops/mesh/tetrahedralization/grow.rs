//! The region plus every cell touching it through a face — the first step of
//! the passes that walk an envelope back into the triangulation.

use super::delaunay::TetMesh;

/// The region plus every cell touching it through a face.
pub fn grow(mesh: &TetMesh, region: &[u32]) -> Vec<u32> {
    let mut out: Vec<u32> = region.to_vec();
    for &t in region {
        for i in 0..4 {
            if let Some(n) = mesh.neighbour(t as usize, i)
                && !out.contains(&(n as u32))
            {
                out.push(n as u32);
            }
        }
    }
    out.sort_unstable();
    out
}
