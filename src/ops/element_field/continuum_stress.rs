//! The zone loop the operators that act on a continuum stress share: the model
//! says which zones carry one, and their dimension which stresses they read.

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
/// A sub-model with no continuum stress gives no zone. It errs when a
/// continuum sub-model's FE space finds no zone of `stress` carrying the
/// `sigma_*` its dimension reads.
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
