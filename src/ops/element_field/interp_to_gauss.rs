//! Interpolation of a nodal field to the Gauss points — the value counterpart
//! of [`crate::ops::element_field::gradient`](fn@crate::ops::element_field::gradient) (which
//! takes the derivatives). Purely geometric, no model/physics involved.
//!
//! `f(ξ_g) = Σ_i f_i N_i(ξ_g)` evaluated cell-by-cell, Gauss point by Gauss
//! point. It turns a **per-node** [`NodeField`] into a **per-element**
//! [`ElementField`] carrying the same component names, ready to feed operators
//! that expect Gauss-point data (e.g.
//! [`crate::ops::element_field::thermal_strain`](fn@crate::ops::element_field::thermal_strain)).

use crate::aggregate::Aggregate;
use crate::containers::element_field::{ElementField, SubElementField};
use crate::containers::field::Field;
use crate::containers::finite_element_space::{FiniteElementSpace, SubFiniteElementSpace};
use crate::containers::node_field::{NodeField, NodeFieldView};
use crate::error::Result;
use crate::handle::Handle;
use crate::models::kernel;

/// Interpolate a nodal `field` to the Gauss points of every subspace of
/// `fespace`: `f(ξ_g) = Σ_i f_i N_i(ξ_g)`.
///
/// The result is an [`ElementField`] carrying the **same component names** as
/// the input, one value per `(cell, Gauss point)`. Runs on the shared parallel
/// driver `models::kernel::nodal_pointwise`.
///
/// Errors: a `field` on another `Coords` than `fespace`'s — the cells read the
/// field at their own node numbers, which only mean something inside one
/// `Coords` (« mismatched Coords »).
///
/// ```
/// # use pyrucast::aggregate::Aggregate;
/// # use pyrucast::atoms::{Band, ElementType, Node};
/// # use pyrucast::containers::element_field::ElementField;
/// # use pyrucast::containers::field::SubField;
/// # use pyrucast::containers::finite_element_space::FiniteElementSpace;
/// # use pyrucast::containers::mesh::{Mesh, SubMesh};
/// # use pyrucast::containers::node_field::NodeField;
/// # use pyrucast::coords::Coords;
/// # use pyrucast::handle::Handle;
/// # use pyrucast::ops::{coords as ops_coords, element_field, field, measure, mesh, node_field};
/// # let coords = Handle::new(Coords::new(2).unwrap());
/// # let n: Vec<Node> = [[0.0, 0.0], [2.0, 0.0], [0.0, 2.0]]
/// #     .iter().map(|p| Node::create_in(coords.clone(), p).unwrap()).collect();
/// # let mut sm = SubMesh::new(coords.clone(), ElementType::TRI3);
/// # sm.add_cell(&[n[0].id(), n[1].id(), n[2].id()]).unwrap();
/// # let mesh = Mesh::from_submesh(sm);
/// # let fes = FiniteElementSpace::lagrange1(&mesh).unwrap();
/// # let support = mesh::poi1_from_nodes(&n).unwrap();
/// # let field = |names: Vec<String>| {
/// #     NodeField::from_submesh(&support.get(0).unwrap(), names).unwrap()
/// # };
/// # let temp = field(vec!["T".into()]);
/// # {
/// #     let mut z = temp.get(0).unwrap().write();
/// #     z.set_value(n[0].id(), "T", 10.0).unwrap();
/// #     z.set_value(n[1].id(), "T", 50.0).unwrap();
/// #     z.set_value(n[2].id(), "T", 90.0).unwrap();
/// # }
/// // A **nodal** field carried to the Gauss points by the shape functions —
/// // what a behaviour law expects, working at the integration point.
/// let g = element_field::interp_to_gauss(&temp, &fes)?;
/// assert_eq!(g.get(0)?.read().components(), &["T".to_string()]);
/// // At the TRI3's edge midpoints, the mean of the two nodes involved.
/// assert!((g.get(0)?.read().value(0, 0, "T")? - 30.0).abs() < 1e-9);
/// // A field on another `Coords` shares no node number: refused.
/// # let other = Handle::new(Coords::new(2).unwrap());
/// # let q = Node::create_in(other.clone(), &[0.0, 0.0]).unwrap();
/// # let support_b = mesh::poi1_from_nodes(&[q]).unwrap();
/// # let field_b =
/// #     NodeField::from_submesh(&support_b.get(0).unwrap(), vec!["T".into()]).unwrap();
/// assert!(element_field::interp_to_gauss(&field_b, &fes).is_err());
/// # Ok::<(), pyrucast::PyrucastError>(())
/// ```
pub fn interp_to_gauss(field: &NodeField, fespace: &FiniteElementSpace) -> Result<ElementField> {
    // A node number only means something inside one `Coords`: the cells read
    // the field at their own node numbers, so the two must stand on one. An
    // empty operand carries no numbering: nothing is mixed, and the call goes
    // on as it did.
    if !field.is_empty() && !fespace.is_empty() {
        crate::coords::ensure_same_coords(&field.coords()?, &fespace.get(0)?.read().coords())?;
    }
    let components = Field::components(field);
    let view = field.view();
    let mut out = ElementField::empty();
    for sub in fespace {
        out.add_sub(Handle::new(interp_to_gauss_zone(sub, &view, &components)?))?;
    }
    Ok(out)
}

/// [`interp_to_gauss`] of the named `components` on one zone — the per-zone
/// body shared with [`strain`](fn@crate::ops::element_field::strain).
pub(crate) fn interp_to_gauss_zone(
    subfespace: &Handle<SubFiniteElementSpace>,
    view: &NodeFieldView,
    components: &[String],
) -> Result<SubElementField> {
    kernel::require_nodal_basis(subfespace, "interp_to_gauss")?;
    // Point kernel: value at Gauss g = Σ_i N_i(g) · f_i, per component.
    let nc = components.len();
    kernel::nodal_pointwise(
        subfespace,
        view,
        components,
        components.to_vec(),
        |cell, g, dofs, out| {
            let shape = cell.field.n(g);
            for (c, o) in out.iter_mut().enumerate().take(nc) {
                let mut v = 0.0;
                for i in 0..cell.geom.n_nodes {
                    v += shape[i] * dofs[i * nc + c];
                }
                *o = v;
            }
            Ok(())
        },
    )
}

// ─── Unit tests ────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use crate::atoms::{ElementType, Node};
    use crate::containers::field::SubField;
    use crate::containers::mesh::{Mesh, SubMesh};
    use crate::containers::node_field::SubNodeField;
    use crate::coords::Coords;
    use crate::handle::Handle;

    /// Constant nodal field ⇒ same value at every Gauss point, same component
    /// names as the input.
    #[test]
    fn constant_field_is_reproduced_at_every_gauss_point() {
        let coords = Handle::new(Coords::new(2).unwrap());
        let a = Node::create_in(coords.clone(), &[0.0, 0.0]).unwrap();
        let b = Node::create_in(coords.clone(), &[1.0, 0.0]).unwrap();
        let c = Node::create_in(coords.clone(), &[0.0, 1.0]).unwrap();
        let mut mesh = Mesh::from_submesh(SubMesh::new(coords, ElementType::TRI3));
        mesh.add_cell(&[a.id(), b.id(), c.id()]).unwrap();
        let fes = FiniteElementSpace::lagrange1(&mesh).unwrap();

        let support =
            Handle::new(SubMesh::poi1_from_nodes(&[a.clone(), b.clone(), c.clone()]).unwrap());
        let mut t = SubNodeField::from_poi1(&support, vec!["T".into()]).unwrap();
        for n in [&a, &b, &c] {
            t.set_value(n.id(), "T", 42.0).unwrap();
        }
        let t = NodeField::from_sub(t);

        let elem = interp_to_gauss(&t, &fes).unwrap();
        let s = elem.get(0).unwrap().read();
        assert_eq!(s.components(), &["T".to_string()]);
        for g in 0..s.gauss_count() {
            assert!((s.value(0, g, "T").unwrap() - 42.0).abs() < 1e-12);
        }
    }

    /// Linear nodal field `T(x) = 1 + 3x` on a SEG2: the shape-function
    /// interpolation is exact, so `T` at each Gauss point equals `1 + 3·x_g`.
    #[test]
    fn linear_field_interpolated_exactly_on_seg2() {
        let coords = Handle::new(Coords::new(1).unwrap());
        let a = Node::create_in(coords.clone(), &[0.0]).unwrap();
        let b = Node::create_in(coords.clone(), &[2.0]).unwrap();
        let mut mesh = Mesh::from_submesh(SubMesh::new(coords, ElementType::SEG2));
        mesh.add_cell(&[a.id(), b.id()]).unwrap();
        let fes = FiniteElementSpace::lagrange1(&mesh).unwrap();

        let support = Handle::new(SubMesh::poi1_from_nodes(&[a.clone(), b.clone()]).unwrap());
        let mut t = SubNodeField::from_poi1(&support, vec!["T".into()]).unwrap();
        t.set_value(a.id(), "T", 1.0).unwrap(); // 1 + 3·0
        t.set_value(b.id(), "T", 7.0).unwrap(); // 1 + 3·2
        let t = NodeField::from_sub(t);

        let elem = interp_to_gauss(&t, &fes).unwrap();
        let s = elem.get(0).unwrap().read();
        // The average of the two Gauss values equals the midpoint value 1 + 3·1 = 4.
        let mean: f64 = (0..s.gauss_count())
            .map(|g| s.value(0, g, "T").unwrap())
            .sum::<f64>()
            / s.gauss_count() as f64;
        assert!((mean - 4.0).abs() < 1e-12, "mean = {mean}");
        // Every Gauss value stays inside the nodal range [1, 7].
        for g in 0..s.gauss_count() {
            let v = s.value(0, g, "T").unwrap();
            assert!((1.0..=7.0).contains(&v), "v = {v}");
        }
    }

    /// Multiple components are interpolated independently, and every subspace of
    /// a multi-zone FE space gets its own zone.
    #[test]
    fn multi_component_multi_subspace() {
        let coords = Handle::new(Coords::new(2).unwrap());
        let n0 = Node::create_in(coords.clone(), &[0.0, 0.0]).unwrap();
        let n1 = Node::create_in(coords.clone(), &[1.0, 0.0]).unwrap();
        let n2 = Node::create_in(coords.clone(), &[0.0, 1.0]).unwrap();
        let n3 = Node::create_in(coords.clone(), &[1.0, 1.0]).unwrap();
        let mut mesh = Mesh::empty();
        let sm_tri = {
            let mut sm = SubMesh::new(coords.clone(), ElementType::TRI3);
            sm.add_cell(&[n0.id(), n1.id(), n2.id()]).unwrap();
            Handle::new(sm)
        };
        let sm_qua = {
            let mut sm = SubMesh::new(coords.clone(), ElementType::QUA4);
            sm.add_cell(&[n0.id(), n1.id(), n3.id(), n2.id()]).unwrap();
            Handle::new(sm)
        };
        mesh.add_sub(sm_tri).unwrap();
        mesh.add_sub(sm_qua).unwrap();
        let fes = FiniteElementSpace::lagrange1(&mesh).unwrap();

        let support = Handle::new(
            SubMesh::poi1_from_nodes(&[n0.clone(), n1.clone(), n2.clone(), n3.clone()]).unwrap(),
        );
        let mut f = SubNodeField::from_poi1(&support, vec!["a".into(), "b".into()]).unwrap();
        for n in [&n0, &n1, &n2, &n3] {
            f.set_value(n.id(), "a", 5.0).unwrap();
            f.set_value(n.id(), "b", -2.0).unwrap();
        }
        let f = NodeField::from_sub(f);

        let elem = interp_to_gauss(&f, &fes).unwrap();
        assert_eq!(elem.len(), 2);
        for zone in 0..2 {
            let s = elem.get(zone).unwrap().read();
            for g in 0..s.gauss_count() {
                assert!((s.value(0, g, "a").unwrap() - 5.0).abs() < 1e-12);
                assert!((s.value(0, g, "b").unwrap() + 2.0).abs() < 1e-12);
            }
        }
    }

    /// The cells read the field at their own node numbers: a field on another
    /// `Coords` shares those numbers, not the nodes — refused.
    #[test]
    fn interp_to_gauss_refuses_a_field_on_another_coords() {
        let coords = Handle::new(Coords::new(1).unwrap());
        let a = Node::create_in(coords.clone(), &[0.0]).unwrap();
        let b = Node::create_in(coords.clone(), &[2.0]).unwrap();
        let mut mesh = Mesh::from_submesh(SubMesh::new(coords, ElementType::SEG2));
        mesh.add_cell(&[a.id(), b.id()]).unwrap();
        let fes = FiniteElementSpace::lagrange1(&mesh).unwrap();

        let support = Handle::new(SubMesh::poi1_from_nodes(&[a.clone(), b.clone()]).unwrap());
        let t = NodeField::from_sub(SubNodeField::from_poi1(&support, vec!["T".into()]).unwrap());
        // The field's own Coords: nothing refused.
        assert!(interp_to_gauss(&t, &fes).is_ok());

        // Another Coords: the same node numbers name other nodes.
        let other = Handle::new(Coords::new(1).unwrap());
        let support_b = Handle::new(
            SubMesh::poi1_from_nodes(&[
                Node::create_in(other.clone(), &[0.0]).unwrap(),
                Node::create_in(other, &[2.0]).unwrap(),
            ])
            .unwrap(),
        );
        let t_b =
            NodeField::from_sub(SubNodeField::from_poi1(&support_b, vec!["T".into()]).unwrap());
        let err = interp_to_gauss(&t_b, &fes).unwrap_err();
        assert!(err.to_string().contains("mismatched Coords"), "{err}");
    }
}
