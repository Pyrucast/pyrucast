//! The principal stresses of a stress field at its Gauss points: the three
//! eigenvalues of the 3 × 3 stress matrix, from the largest to the smallest.
//!
//! Which zones carry a continuum stress, and on which FE space, only the model
//! knows. The model is therefore the first argument, as for
//! [`elastic_stress`](fn@crate::ops::element_field::elastic_stress).

use crate::containers::element_field::ElementField;
use crate::containers::model::Model;
use crate::error::Result;

/// The three components [`principal_stress`] writes, from the largest to the
/// smallest.
const COMPONENTS: [&str; 3] = ["sigma_1", "sigma_2", "sigma_3"];

/// Principal stresses of `stress` at the Gauss points of every continuum
/// sub-model of `model`: the three eigenvalues of the stress matrix, from the
/// largest to the smallest.
///
/// `stress` carries the stresses the laws write (`sigma_xx`, …): the dimension
/// of each sub-model says which components to read:
///
/// | dimension | read | taken as zero |
/// |---|---|---|
/// | 3-D | the six `sigma_*` | — |
/// | 2-D (every kinematics) | `sigma_xx`, `sigma_yy`, `sigma_zz`, `sigma_xy` | `yz`, `xz` |
///
/// In 2-D the out-of-plane stress `sigma_zz` takes its place in the order with
/// the two in-plane values, so `sigma_1` is always the largest.
///
/// Returns one zone per continuum sub-model, on its FE space and Gauss points,
/// with the three components `"sigma_1"`, `"sigma_2"`, `"sigma_3"` in that
/// order. A sub-model with no continuum stress (a conduction, a bar, a beam,
/// a constraint) contributes no zone.
///
/// Errors: no zone of `stress` on a sub-model's FE space carrying the
/// components its dimension reads.
///
/// ```
/// # use pyrucast::aggregate::Aggregate;
/// # use pyrucast::atoms::{ElementType, Node};
/// # use pyrucast::containers::element_field::ElementField;
/// # use pyrucast::containers::field::SubField;
/// # use pyrucast::containers::finite_element_space::FiniteElementSpace;
/// # use pyrucast::containers::mesh::{Mesh, SubMesh};
/// # use pyrucast::coords::Coords;
/// # use pyrucast::handle::Handle;
/// # use pyrucast::models::symmetry::MaterialSymmetry;
/// # use pyrucast::models::tensor::Kinematics;
/// # use pyrucast::ops::element_field::{self, StrainMeasure};
/// # use pyrucast::ops::model;
/// # let coords = Handle::new(Coords::new(2).unwrap());
/// # let n: Vec<Node> = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]
/// #     .iter().map(|p| Node::create_in(coords.clone(), p).unwrap()).collect();
/// # let mut sm = SubMesh::new(coords.clone(), ElementType::TRI3);
/// # sm.add_cell(&[n[0].id(), n[1].id(), n[2].id()]).unwrap();
/// # let fes = FiniteElementSpace::lagrange1(&Mesh::from_submesh(sm)).unwrap();
/// let plate = model::elasticity(&fes, Kinematics::PlaneStress, MaterialSymmetry::Isotropic, StrainMeasure::Linear)?;
/// let sigma = ElementField::new(
///     &fes, vec!["sigma_xx".into(), "sigma_yy".into(), "sigma_zz".into(), "sigma_xy".into()])?;
/// sigma.get(0)?.write().set_uniform("sigma_xy", 100.0)?;
/// // Pure shear: the principal stresses are +100, 0 and −100.
/// let p = element_field::principal_stress(&plate, &sigma)?;
/// let zone = p.get(0)?.read();
/// assert!((zone.value(0, 0, "sigma_1")? - 100.0).abs() < 1e-9);
/// assert!(zone.value(0, 0, "sigma_2")?.abs() < 1e-9);
/// assert!((zone.value(0, 0, "sigma_3")? + 100.0).abs() < 1e-9);
/// # Ok::<(), pyrucast::PyrucastError>(())
/// ```
pub fn principal_stress(model: &Model, stress: &ElementField) -> Result<ElementField> {
    super::continuum_stress::from_stress(model, stress, &COMPONENTS, |s, out| {
        // The three eigenvalues, in no particular order.
        let eigenvalues = crate::models::tensor::symmetric_matrix(s).symmetric_eigenvalues();
        out.iter_mut()
            .zip(eigenvalues.iter())
            .for_each(|(slot, &value)| *slot = value);
        // Largest first.
        out.sort_unstable_by(|a, b| b.total_cmp(a));
    })
}

// ─── Unit tests ────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::super::continuum_stress::fixtures::*;
    use super::*;
    use crate::aggregate::Aggregate;
    use crate::models::tensor::Kinematics;

    fn principal(p: &ElementField, name: &str) -> f64 {
        p.get(0).unwrap().read().value(0, 0, name).unwrap()
    }

    #[test]
    fn full_3d_returns_the_three_eigenvalues_in_order() {
        let fes = tet4();
        // [xx, yy, zz, yz, xz, xy]
        let s = stress(&fes, &FULL, &[14.0, -1.0, 5.0, 16.0, 14.0, -2.0]);
        let p = principal_stress(&solid(&fes, Kinematics::Full3D), &s).unwrap();
        // The stress is 27 a aᵀ + 9 b bᵀ − 18 c cᵀ with the unit vectors
        // a = (2, 1, 2)/3, b = (−2, 2, 1)/3 and c = (1, 2, −2)/3.
        assert!((principal(&p, "sigma_1") - 27.0).abs() < 1e-9);
        assert!((principal(&p, "sigma_2") - 9.0).abs() < 1e-9);
        assert!((principal(&p, "sigma_3") + 18.0).abs() < 1e-9);
    }

    #[test]
    fn plane_strain_sorts_the_out_of_plane_stress_with_the_others() {
        let fes = tri3();
        let s = stress(
            &fes,
            &["sigma_xx", "sigma_yy", "sigma_zz", "sigma_xy"],
            &[10.0, 0.0, 30.0, 0.0],
        );
        let p = principal_stress(&solid(&fes, Kinematics::PlaneStrain), &s).unwrap();
        // sigma_zz = 30 takes the first place.
        assert!((principal(&p, "sigma_1") - 30.0).abs() < 1e-9);
        assert!((principal(&p, "sigma_2") - 10.0).abs() < 1e-9);
        assert!(principal(&p, "sigma_3").abs() < 1e-9);
    }
}
