//! Widening a pocket of cells: [`grow`] takes the region plus every cell
//! touching it through a face, [`grow_across`] the cells lying beyond given
//! faces. Both are the fallback the walk-back passes take when the rebuild
//! of the current pocket fails.

use std::collections::HashSet;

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

/// Take in the cells lying beyond `faces`, and say whether anything moved.
///
/// A face with nothing beyond it is on the outer surface of the mesh, so
/// there is nothing to swallow and the pocket cannot be widened there.
pub fn grow_across(mesh: &TetMesh, region: &mut Vec<u32>, faces: &[[u32; 3]]) -> bool {
    let mut held: HashSet<u32> = region.iter().copied().collect();
    let mut grew = false;
    for f in faces {
        let Some(owners) = mesh.face_owners(f) else {
            continue;
        };
        for (t, _) in owners {
            if held.insert(t) {
                region.push(t);
                grew = true;
            }
        }
    }
    grew
}
