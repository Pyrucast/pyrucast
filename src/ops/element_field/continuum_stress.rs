//! The zone loop shared by the operators that act on a continuum stress: the
//! model says which zones carry one, and the dimension of each zone which
//! stresses it reads.

use crate::aggregate::Aggregate;
use crate::containers::element_field::ElementField;
use crate::containers::field::SubField;
use crate::containers::model::Model;
use crate::error::Result;
use crate::handle::Handle;
use crate::models::kernel;
use crate::models::tensor;

/// One zone per continuum sub-model of `model`, on its FE space and Gauss
/// points, carrying `components`: at each point, `point` receives the stresses
/// `sigma_*` the zone carries, gathered into `[xx, yy, zz, yz, xz, xy]` — the
/// slots a 2-D zone does not carry stay zero — and fills the output row.
///
/// A sub-model with no continuum stress gives no zone. It fails when no zone of
/// `stress` on a continuum sub-model's FE space carries the `sigma_*` its
/// dimension reads.
pub(super) fn from_stress(
    model: &Model,
    stress: &ElementField,
    components: &[&str],
    point: impl Fn(&[f64; 6], &mut [f64]) + Sync,
) -> Result<ElementField> {
    let mut out = ElementField::empty();
    for sub_model in model {
        // What the zone needs, read under the sub-model lock and released
        // before any field lock is taken.
        let zone = {
            let sub = sub_model.read();
            sub.as_kind().as_behavior().and_then(|b| {
                b.continuum()
                    .map(|continuum| (continuum.fespace().clone(), continuum.space_dim()))
            })
        };
        let Some((fespace, space_dim)) = zone else {
            continue; // no continuum stress: no zone
        };

        // The stresses the zone carries, in the order the laws' indices
        // assume, and where each sits in the input row: resolved once for the
        // zone, before the loop on the points.
        let names = tensor::voigt_names("sigma", space_dim);
        let refs: Vec<&str> = names.iter().map(String::as_str).collect();
        let input = stress.sub_for_fespace_with(&fespace, &names, &[])?;
        let input = input.read();
        let at = input.resolve_components(&refs, "stress")?;
        let slots = tensor::voigt_slots(space_dim);

        let zone = kernel::element_pointwise(
            &fespace,
            &input,
            // The point reads neither a previous state nor a material; the
            // driver wants fields, so it gets one it never indexes.
            &input,
            &input,
            components.iter().map(|c| c.to_string()).collect(),
            |_geom, _g, row, _prev, _mat, out_row| {
                let mut s = [0.0_f64; 6];
                for (&k, &i) in slots.iter().zip(&at) {
                    s[k] = row[i];
                }
                point(&s, out_row);
                Ok(())
            },
        )?;
        out.add_sub(Handle::new(zone))?;
    }
    Ok(out)
}

/// What the unit tests of the operators built on [`from_stress`] share.
#[cfg(test)]
pub(super) mod fixtures {
    use crate::aggregate::Aggregate;
    use crate::atoms::{ElementType, Node};
    use crate::containers::element_field::ElementField;
    use crate::containers::field::SubField;
    use crate::containers::finite_element_space::FiniteElementSpace;
    use crate::containers::mesh::{Mesh, SubMesh};
    use crate::containers::model::Model;
    use crate::coords::Coords;
    use crate::handle::Handle;
    use crate::models::symmetry::MaterialSymmetry;
    use crate::models::tensor::Kinematics;
    use crate::ops::element_field::StrainMeasure;
    use crate::ops::model;

    /// The six stresses a 3-D solid carries.
    pub const FULL: [&str; 6] = [
        "sigma_xx", "sigma_yy", "sigma_zz", "sigma_yz", "sigma_xz", "sigma_xy",
    ];

    /// The FE space of one TET4.
    pub fn tet4() -> FiniteElementSpace {
        let coords = Handle::new(Coords::new(3).unwrap());
        let n: Vec<Node> = [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ]
        .iter()
        .map(|p| Node::create_in(coords.clone(), p).unwrap())
        .collect();
        let mut sm = SubMesh::new(coords, ElementType::TET4);
        sm.add_cell(&[n[0].id(), n[1].id(), n[2].id(), n[3].id()])
            .unwrap();
        FiniteElementSpace::lagrange1(&Mesh::from_submesh(sm)).unwrap()
    }

    /// The FE space of one TRI3.
    pub fn tri3() -> FiniteElementSpace {
        let coords = Handle::new(Coords::new(2).unwrap());
        let n: Vec<Node> = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]
            .iter()
            .map(|p| Node::create_in(coords.clone(), p).unwrap())
            .collect();
        let mut sm = SubMesh::new(coords, ElementType::TRI3);
        sm.add_cell(&[n[0].id(), n[1].id(), n[2].id()]).unwrap();
        FiniteElementSpace::lagrange1(&Mesh::from_submesh(sm)).unwrap()
    }

    /// An isotropic elastic solid on `fes`.
    pub fn solid(fes: &FiniteElementSpace, kinematics: Kinematics) -> Model {
        model::elasticity(
            fes,
            kinematics,
            MaterialSymmetry::Isotropic,
            StrainMeasure::Linear,
        )
        .unwrap()
    }

    /// A uniform stress field carrying `names` with `values`.
    pub fn stress(fes: &FiniteElementSpace, names: &[&str], values: &[f64]) -> ElementField {
        let field = ElementField::new(fes, names.iter().map(|s| s.to_string()).collect()).unwrap();
        for (name, &v) in names.iter().zip(values) {
            field.get(0).unwrap().write().set_uniform(name, v).unwrap();
        }
        field
    }
}
