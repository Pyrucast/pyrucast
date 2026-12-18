//! The 0/1 rewrite shared by the two band masks:
//! [`node_field::mask`](crate::ops::node_field::mask) and
//! [`element_field::mask`](crate::ops::element_field::mask).
//!
//! The masks are two monomorphic operators, filed by their produced
//! container; the zone rewrite they both perform is generic code, and lives
//! here — one copy, not two. It is an internal primitive, not an operator:
//! nothing is exposed from it.

use crate::atoms::Band;
use crate::containers::field::SubField;
use crate::ops::mesh::select::components_to_test;

/// Rewrite `sub` into its 0/1 mask: each **tested** component becomes `1.0`
/// inside the band and `0.0` outside; untested components stay `1.0`.
///
/// Components are the innermost storage axis for both field flavours, so a
/// single flat pass with `idx % ncomp` handles nodes and Gauss points alike.
pub(crate) fn mask_zone<S>(sub: &S, band: &Band, components: &Option<Vec<String>>) -> S
where
    S: SubField + Clone,
{
    let ncomp = sub.component_count();
    // Which component indices are tested? `None` ⇒ the zone lacks a
    // requested component — nothing to test, leave it identity (all 1.0).
    let mut tested = vec![false; ncomp];
    if let Some(idx) = components_to_test(sub.components(), components) {
        for i in idx {
            tested[i] = true;
        }
    }
    let mut out = sub.clone();
    for (i, v) in out.values_mut().iter_mut().enumerate() {
        *v = if tested[i % ncomp] {
            f64::from(band.contains(*v))
        } else {
            1.0
        };
    }
    out
}
