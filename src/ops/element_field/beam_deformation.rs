//! Generalised **section strains** of a beam, at the Gauss points — the
//! geometric producer of the behaviour input for
//! a [`Beam`](crate::models::beam::Beam), Timoshenko or Bernoulli.
//!
//! One operator for the three configurations, dispatching on the dimension of
//! the mesh exactly as the physics does: there is no per-configuration
//! variant, the dispatch is the whole surface.
//!
//! Per element it applies the beam's own strain-displacement matrix
//! [`crate::models::beam::b_into`] to the nodal degrees of freedom — the
//! strains *are* `B · u`, and this operator is that product and nothing else.
//! `B` carries the local axes (`x'` along the beam, `y'`/`z'` from the same
//! automatic reference as the stiffness kernels) inside its own columns, so
//! there is no frame to build here and nothing to rotate back.
//!
//! The **material** is required, `Φ = 12EI/(G·A_s·L²)` deciding how the
//! curvature is distributed. A material carrying no shear area — a
//! [Bernoulli](crate::models::beam::Beam) beam's, which declares no `A_s`
//! (nor `A_sy`/`A_sz` in 3-D, where `G` stays for the torsion) — means `Φ = 0`,
//! so the same operator serves both theories without being told which. The
//! material contract each declares already says it.
//!
//! | `Coords` | DOFs read | components produced |
//! |---|---|---|
//! | 1-D | `w, theta` | `kappa, gamma` |
//! | 2-D | `u_x, u_y, r_z` | `eps, kappa, gamma` |
//! | 3-D | six | `eps, kappa_y, kappa_z, torsion, gamma_y, gamma_z` |
//!
//! The strains are evaluated **at each Gauss point** from the element's own
//! interpolation: the curvature varies along an unloaded span (`M' = V`) and
//! only the shear is constant (`V' = 0`). The axial and torsional terms stay
//! element-constant, their fields being genuinely linear.
//!
//! The transpose of the same `B` is what
//! [`crate::ops::node_field::internal_forces`](fn@crate::ops::node_field::internal_forces)
//! integrates against the section forces, so a beam's residual and its strains
//! cannot drift apart.
//!
//! Feed the result to [`crate::ops::element_field::behavior::integrate`]; the
//! beam physics turns it into the section forces.

use crate::aggregate::Aggregate;
use crate::containers::element_field::{ElementField, SubElementField};
use crate::containers::field::{Field, SubField};
use crate::containers::finite_element_space::{FiniteElementSpace, SubFiniteElementSpace};
use crate::containers::node_field::{NodeField, NodeFieldView};
use crate::error::{PyrucastError, Result};
use crate::handle::Handle;
use crate::models::beam::{self, BeamB, BeamModel};
use crate::models::{kernel, owned_components};

/// Generalised section strains of a frame displacement/rotation `field` at the
/// Gauss points of every subspace of `fespace`.
///
/// The field must carry the frame DOFs of the configuration: `u_x, u_y, rz`
/// in 2-D, or `u_x, u_y, u_z, r_x, r_y, r_z` in 3-D. Each subspace must be
/// oriented `SEG2` in that same configuration (as required by the frame
/// physics).
///
/// Errors: a `field` on another `Coords` than `fespace`'s — the cells read the
/// field at their own node numbers, which only mean something inside one
/// `Coords` (« mismatched Coords »).
///
/// ```
/// # use pyrucast::aggregate::Aggregate;
/// # use pyrucast::atoms::{ElementType, Interpolation, Node};
/// # use pyrucast::containers::element_field::ElementField;
/// # use pyrucast::containers::field::SubField;
/// # use pyrucast::containers::finite_element_space::FiniteElementSpace;
/// # use pyrucast::containers::mesh::{Mesh, SubMesh};
/// # use pyrucast::containers::node_field::NodeField;
/// # use pyrucast::coords::Coords;
/// # use pyrucast::handle::Handle;
/// # use pyrucast::ops::{element_field, mesh};
/// # let coords = Handle::new(Coords::new(2).unwrap());
/// # let n: Vec<Node> = [[0.0, 0.0], [2.0, 0.0]]
/// #     .iter().map(|p| Node::create_in(coords.clone(), p).unwrap()).collect();
/// # let mut sm = SubMesh::new(coords.clone(), ElementType::SEG2);
/// # sm.add_cell(&[n[0].id(), n[1].id()]).unwrap();
/// # let bar = Mesh::from_submesh(sm);
/// # let fes = FiniteElementSpace::new(&bar, Interpolation::ModelEmbedded)?;
/// # let support = mesh::poi1_from_nodes(&n)?;
/// # let u = NodeField::from_submesh(&support.get(0)?,
/// #     vec!["u_x".into(), "u_y".into(), "r_z".into()])?;
/// # let mut mat = ElementField::new(&fes,
/// #     vec!["E".into(), "A".into(), "I".into(), "G".into(), "A_s".into()])?;
/// # for c in ["E", "A", "I", "G", "A_s"] { mat.get(0)?.write().set_uniform(c, 1.0)?; }
/// // A beam's **generalized** strains: elongation, curvature, distortion —
/// // not a tensor, the section being reduced to three numbers.
/// u.get(0)?.write().set_value(n[1].id(), "u_x", 1.0)?;
/// let d = element_field::beam_deformation(&u, &fes, &mat)?;
/// assert_eq!(d.get(0)?.read().components(),
///            &["eps".to_string(), "kappa".to_string(), "gamma".to_string()]);
/// // An elongation of 1 over a span of 2: ε = 0.5, and nothing else.
/// assert!((d.get(0)?.read().value(0, 0, "eps")? - 0.5).abs() < 1e-12);
/// assert!(d.get(0)?.read().value(0, 0, "kappa")?.abs() < 1e-12);
/// // A field on another `Coords` shares node numbers, not nodes: refused.
/// # let other = Handle::new(Coords::new(2).unwrap());
/// # let q = Node::create_in(other.clone(), &[0.0, 0.0]).unwrap();
/// # let support_b = mesh::poi1_from_nodes(&[q])?;
/// # let u_b = NodeField::from_submesh(&support_b.get(0)?,
/// #     vec!["u_x".into(), "u_y".into(), "r_z".into()])?;
/// assert!(element_field::beam_deformation(&u_b, &fes, &mat).is_err());
/// # Ok::<(), pyrucast::PyrucastError>(())
/// ```
pub fn beam_deformation(
    field: &NodeField,
    fespace: &FiniteElementSpace,
    material: &ElementField,
) -> Result<ElementField> {
    crate::coords::ensure_field_on_fespace(field, fespace)?;
    let components = Field::components(field);
    let view = field.view();
    let mut out = ElementField::empty();
    for sub in fespace {
        let mat = material.sub_for_fespace(sub)?;
        out.add_sub(Handle::new(beam_deformation_zone(
            sub,
            &view,
            &components,
            &mat,
        )?))?;
    }
    Ok(out)
}

/// Section strains on one oriented `SEG2` subspace. Dispatches on the
/// configuration's spatial dimension (2-D vs 3-D frame).
pub(crate) fn beam_deformation_zone(
    subfespace: &Handle<SubFiniteElementSpace>,
    view: &NodeFieldView,
    components: &[String],
    material: &Handle<SubElementField>,
) -> Result<SubElementField> {
    // The configuration reads off the dimension, and with it the DOFs read and
    // the strains produced — the operator has no table of its own.
    let (space_dim, n_nodes) = {
        let s = subfespace.read();
        (s.space_dim(), s.nodes_per_cell())
    };
    let model = BeamModel::from_space_dim(space_dim)
        .map_err(|e| PyrucastError::Message(format!("beam_deformation: {e}")))?;
    if n_nodes != 2 {
        return Err(PyrucastError::Message(format!(
            "beam_deformation: a beam must be SEG2 (2 nodes/cell), got {n_nodes}"
        )));
    }
    // The field must carry every frame DOF up front: a component no zone
    // defines reads as zero in the gather.
    for required in model.primal() {
        if !components.iter().any(|c| c == required) {
            return Err(PyrucastError::Message(format!(
                "beam_deformation: the field must carry a '{required}' component (has: [{}])",
                components.join(", ")
            )));
        }
    }

    let mat = material.read();
    // The section constants, located **once for the zone**: one bending plane
    // in 1-D/2-D, two in 3-D — resolved here, not by name at every cell.
    let slots: Vec<BendingSlots> = if space_dim == 3 {
        vec![
            BendingSlots::resolve(&mat, "I_z", "A_sy")?,
            BendingSlots::resolve(&mat, "I_y", "A_sz")?,
        ]
    } else {
        vec![BendingSlots::resolve(&mat, "I", "A_s")?]
    };

    let strains = owned_components(model.strains());
    let n_comp = strains.len();
    // `dofs` follows the columns of `B`: node-major, variable-minor.
    kernel::nodal_cellwise(
        subfespace,
        view,
        &owned_components(model.primal()),
        strains,
        |cell, dofs, out| {
            let geom = &cell.geom;
            let (xa, xb) = (geom.node_coord(0), geom.node_coord(1));
            // `Φ` is a fact of the cell: it depends on the material and the
            // span, neither of which moves between Gauss points. The span goes
            // through the shared guard: `b_into` divides by it.
            let row = mat.row(geom.cell, 0);
            let l = beam::guarded_span(xa, xb, geom.cell, "beam_deformation")?;
            let mut phi = [0.0_f64; 2];
            for (phi, slot) in phi.iter_mut().zip(&slots) {
                *phi = slot.phi(row, l)?;
            }
            // Outside the Gauss loop: `b_into` rewrites the whole block it
            // occupies.
            let mut b: BeamB = [[0.0; 12]; 6];
            for (g, point) in out.chunks_exact_mut(n_comp).enumerate() {
                // SEG2's reference runs over [-1, 1]; the beam's own functions
                // over [0, 1].
                let xi = 0.5 * (geom.gauss_xi(g)[0] + 1.0);
                beam::b_into(model, xa, xb, phi, xi, &mut b);
                for (strain, brow) in point.iter_mut().zip(&b) {
                    *strain = brow.iter().zip(dofs).map(|(b, d)| b * d).sum();
                }
            }
            Ok(())
        },
    )
}

/// Where a bending plane's section constants sit in the material row, resolved
/// **once for the zone**.
///
/// A material carrying **no shear area** has `Φ = 0`, and that is not a
/// fallback: each theory declares its own material contract, and
/// [Bernoulli](crate::models::beam::Beam) deliberately declares no shear area
/// (`A_s`, or `A_sy`/`A_sz` in 3-D). The absence *is* the statement that there
/// is no shear compliance — so this operator needs no model to tell the two
/// theories apart, the material it is handed having already said which.
#[derive(Clone, Copy)]
struct BendingSlots {
    e: usize,
    i: usize,
    /// `(G, A_s)`, or `None` when the theory declares no shear compliance.
    shear: Option<(usize, usize)>,
    /// The area's name, for the error when `G·A_s` is not positive.
    a_s_name: &'static str,
}

impl BendingSlots {
    fn resolve(
        mat: &SubElementField,
        i_name: &'static str,
        a_s_name: &'static str,
    ) -> Result<Self> {
        let need = |name: &str| -> Result<usize> {
            mat.component_index(name).ok_or_else(|| {
                PyrucastError::Message(format!(
                    "beam_deformation: the material carries no `{name}`"
                ))
            })
        };
        Ok(Self {
            e: need("E")?,
            i: need(i_name)?,
            shear: mat.component_index("G").zip(mat.component_index(a_s_name)),
            a_s_name,
        })
    }

    /// `Φ`, the ratio of bending to shear compliance, from this cell's row.
    fn phi(&self, row: &[f64], l: f64) -> Result<f64> {
        let ei = row[self.e] * row[self.i];
        let gas = match self.shear {
            Some((g, a_s)) => Some(beam::shear_gas(
                row[g],
                row[a_s],
                self.a_s_name,
                "beam_deformation",
            )?),
            None => None,
        };
        Ok(beam::phi(ei, gas, l))
    }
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

    /// Build a one-cell frame FE space between two nodes plus a `(w,θ)`/DOF
    /// node field, returning `(fespace, node_a, node_b, field)`. `space_dim`
    /// selects the 2-D or 3-D DOF set.
    fn one_element(
        space_dim: u8,
        a: &[f64],
        b: &[f64],
    ) -> (FiniteElementSpace, Node, Node, Handle<SubMesh>) {
        let coords = Handle::new(Coords::new(space_dim).unwrap());
        let na = Node::create_in(coords.clone(), a).unwrap();
        let nb = Node::create_in(coords.clone(), b).unwrap();
        let mut mesh = Mesh::from_submesh(SubMesh::new(coords, ElementType::SEG2));
        mesh.add_cell(&[na.id(), nb.id()]).unwrap();
        let fes = FiniteElementSpace::lagrange1(&mesh).unwrap();
        let support = Handle::new(SubMesh::poi1_from_nodes(&[na.clone(), nb.clone()]).unwrap());
        (fes, na, nb, support)
    }

    /// A uniform material on a subspace, with whatever components the
    /// configuration needs to build `Φ`.
    fn material(fes: &FiniteElementSpace, pairs: &[(&str, f64)]) -> ElementField {
        let names: Vec<String> = pairs.iter().map(|(c, _)| (*c).to_string()).collect();
        let mut m = SubElementField::new(fes.get(0).unwrap(), names).unwrap();
        for (c, v) in pairs {
            m.set_uniform(c, *v).unwrap();
        }
        let mut out = ElementField::empty();
        out.add_sub(Handle::new(m)).unwrap();
        out
    }

    /// `∫₀^L κ dx = θ(L) − θ(0)`, by construction of the curvature. It holds
    /// for **any** `Φ`, which is what makes it the right assertion: the exact
    /// element's curvature is not constant, so pinning one value would test
    /// the wrong thing.
    fn integrated_curvature(
        s: &SubElementField,
        fes: &FiniteElementSpace,
        comp: &str,
        l: f64,
    ) -> f64 {
        let sub = fes.get(0).unwrap().read();
        (0..sub.gauss_count())
            .map(|g| s.value(0, g, comp).unwrap() * sub.gauss_weight(g).unwrap())
            .sum::<f64>()
            * l
            / 2.0 // SEG2's reference measure is 2, the element's length is L
    }

    /// Horizontal 2-D element (local = global): the axial strain is constant
    /// and exact, the curvature integrates to the rotation it came from, and
    /// the shear is constant along the span.
    #[test]
    fn horizontal_2d_strains() {
        let l = 2.0;
        let (fes, a, b, support) = one_element(2, &[0.0, 0.0], &[l, 0.0]);
        let mut f =
            SubNodeField::from_poi1(&support, vec!["u_x".into(), "u_y".into(), "r_z".into()])
                .unwrap();
        f.set_value(a.id(), "u_x", 0.0).unwrap();
        f.set_value(b.id(), "u_x", 0.5 * l).unwrap();
        f.set_value(a.id(), "r_z", 0.0).unwrap();
        f.set_value(b.id(), "r_z", 0.25 * l).unwrap();
        let f = NodeField::from_sub(f);
        let mat = material(
            &fes,
            &[("E", 1.0), ("A", 1.0), ("I", 1.0), ("G", 1.0), ("A_s", 1.0)],
        );

        let def = beam_deformation(&f, &fes, &mat).unwrap();
        let s = def.get(0).unwrap().read();
        assert_eq!(s.components(), &["eps", "kappa", "gamma"]);
        for g in 0..s.gauss_count() {
            assert!((s.value(0, g, "eps").unwrap() - 0.5).abs() < 1e-12);
        }
        // The curvature integrates to Δθ = 0.25·L.
        let total = integrated_curvature(&s, &fes, "kappa", l);
        assert!((total - 0.25 * l).abs() < 1e-10, "∫κ = {total}");
        // The shear is constant — an unloaded span carries a constant `V`.
        let g0 = s.value(0, 0, "gamma").unwrap();
        for g in 1..s.gauss_count() {
            assert!((s.value(0, g, "gamma").unwrap() - g0).abs() < 1e-12);
        }
    }

    /// The cells read the field at their own node numbers: a field on another
    /// `Coords` shares those numbers, not the nodes — refused.
    #[test]
    fn beam_deformation_refuses_a_field_on_another_coords() {
        let (fes, _a, _b, support) = one_element(2, &[0.0, 0.0], &[2.0, 0.0]);
        let f = NodeField::from_sub(
            SubNodeField::from_poi1(&support, vec!["u_x".into(), "u_y".into(), "r_z".into()])
                .unwrap(),
        );
        let mat = material(
            &fes,
            &[("E", 1.0), ("A", 1.0), ("I", 1.0), ("G", 1.0), ("A_s", 1.0)],
        );
        // The field's own Coords: nothing refused.
        assert!(beam_deformation(&f, &fes, &mat).is_ok());

        // Another Coords: the same node numbers name other nodes.
        let other = Handle::new(Coords::new(2).unwrap());
        let support_b = Handle::new(
            SubMesh::poi1_from_nodes(&[
                Node::create_in(other.clone(), &[0.0, 0.0]).unwrap(),
                Node::create_in(other, &[2.0, 0.0]).unwrap(),
            ])
            .unwrap(),
        );
        let f_b = NodeField::from_sub(
            SubNodeField::from_poi1(&support_b, vec!["u_x".into(), "u_y".into(), "r_z".into()])
                .unwrap(),
        );
        let err = beam_deformation(&f_b, &fes, &mat).unwrap_err();
        assert!(err.to_string().contains("mismatched Coords"), "{err}");
    }

    /// The same element stood on end: the strains are read in the **local**
    /// frame, so rotating the member and its DOFs together changes nothing.
    #[test]
    fn vertical_2d_strains_are_rotated() {
        let l = 2.0;
        let (fes, a, b, support) = one_element(2, &[0.0, 0.0], &[0.0, l]);
        let mut f =
            SubNodeField::from_poi1(&support, vec!["u_x".into(), "u_y".into(), "r_z".into()])
                .unwrap();
        // Axial is now along y.
        f.set_value(a.id(), "u_y", 0.0).unwrap();
        f.set_value(b.id(), "u_y", 0.5 * l).unwrap();
        f.set_value(a.id(), "r_z", 0.0).unwrap();
        f.set_value(b.id(), "r_z", 0.25 * l).unwrap();
        let f = NodeField::from_sub(f);
        let mat = material(
            &fes,
            &[("E", 1.0), ("A", 1.0), ("I", 1.0), ("G", 1.0), ("A_s", 1.0)],
        );

        let def = beam_deformation(&f, &fes, &mat).unwrap();
        let s = def.get(0).unwrap().read();
        for g in 0..s.gauss_count() {
            assert!((s.value(0, g, "eps").unwrap() - 0.5).abs() < 1e-12);
        }
        let total = integrated_curvature(&s, &fes, "kappa", l);
        assert!((total - 0.25 * l).abs() < 1e-10, "∫κ = {total}");
    }

    /// 3-D: the axial and the torsion stay constant (their fields really are
    /// linear), and each bending plane's curvature integrates to its own
    /// rotation difference.
    #[test]
    fn horizontal_3d_strains() {
        let l = 2.0;
        let (fes, a, b, support) = one_element(3, &[0.0, 0.0, 0.0], &[l, 0.0, 0.0]);
        let mut f = SubNodeField::from_poi1(
            &support,
            ["u_x", "u_y", "u_z", "r_x", "r_y", "r_z"]
                .iter()
                .map(|s| (*s).to_string())
                .collect(),
        )
        .unwrap();
        f.set_value(b.id(), "u_x", 0.5 * l).unwrap();
        f.set_value(b.id(), "r_x", 0.1 * l).unwrap();
        f.set_value(b.id(), "r_z", 0.25 * l).unwrap();
        let _ = a;
        let f = NodeField::from_sub(f);
        let mat = material(
            &fes,
            &[
                ("E", 1.0),
                ("A", 1.0),
                ("I_y", 1.0),
                ("I_z", 1.0),
                ("G", 1.0),
                ("A_sy", 1.0),
                ("A_sz", 1.0),
            ],
        );

        let def = beam_deformation(&f, &fes, &mat).unwrap();
        let s = def.get(0).unwrap().read();
        for g in 0..s.gauss_count() {
            assert!((s.value(0, g, "eps").unwrap() - 0.5).abs() < 1e-12);
            assert!((s.value(0, g, "torsion").unwrap() - 0.1).abs() < 1e-12);
        }
        // The x'-y' plane bends: ∫κ_z = Δθ_z.
        let total = integrated_curvature(&s, &fes, "kappa_z", l);
        assert!((total - 0.25 * l).abs() < 1e-10, "∫κ_z = {total}");
    }

    /// The sign of `κ_y`: the x'-z' plane feeds its rotation negated and takes
    /// its curvature back negated with it, so `∫κ_y dx = Δθ_y` — the same
    /// relation the x'-y' plane holds. A sign slip anywhere in the flip would
    /// give a wrong `M_y`, and nothing else here would notice.
    #[test]
    fn the_y_plane_curvature_integrates_to_its_rotation() {
        let l = 2.0;
        let (fes, _a, b, support) = one_element(3, &[0.0, 0.0, 0.0], &[l, 0.0, 0.0]);
        let mut f = SubNodeField::from_poi1(
            &support,
            ["u_x", "u_y", "u_z", "r_x", "r_y", "r_z"]
                .iter()
                .map(|s| (*s).to_string())
                .collect(),
        )
        .unwrap();
        // A rotation about y alone: the x'-z' plane's own rotation.
        f.set_value(b.id(), "r_y", 0.25 * l).unwrap();
        let f = NodeField::from_sub(f);
        let mat = material(
            &fes,
            &[
                ("E", 1.0),
                ("A", 1.0),
                ("I_y", 1.0),
                ("I_z", 1.0),
                ("G", 1.0),
                ("A_sy", 1.0),
                ("A_sz", 1.0),
            ],
        );

        let def = beam_deformation(&f, &fes, &mat).unwrap();
        let s = def.get(0).unwrap().read();
        let total = integrated_curvature(&s, &fes, "kappa_y", l);
        assert!(
            (total - 0.25 * l).abs() < 1e-10,
            "∫κ_y = {total}, want Δθ_y = {}",
            0.25 * l
        );
    }

    /// A rigid rotation about the global Y axis strains nothing: the deflection
    /// `−φ·x` together with the rotation `φ` is exactly what the x'-z' plane's
    /// sign flip asks for — `γ_z = w'_,x + θy'` and `κ_y = θy'_,x` both
    /// vanish. A wrong sign between the rotation and the deflection would
    /// leave a shear or a curvature behind.
    #[test]
    fn a_rigid_rotation_about_y_strains_nothing() {
        let (l, phi) = (2.0, 0.1);
        let (fes, a, b, support) = one_element(3, &[0.0, 0.0, 0.0], &[l, 0.0, 0.0]);
        let mut f = SubNodeField::from_poi1(
            &support,
            ["u_x", "u_y", "u_z", "r_x", "r_y", "r_z"]
                .iter()
                .map(|s| (*s).to_string())
                .collect(),
        )
        .unwrap();
        // A point at x moves to z = −φ·x under the rotation; the section
        // follows it with r_y = φ.
        f.set_value(a.id(), "r_y", phi).unwrap();
        f.set_value(b.id(), "u_z", -phi * l).unwrap();
        f.set_value(b.id(), "r_y", phi).unwrap();
        let f = NodeField::from_sub(f);
        let mat = material(
            &fes,
            &[
                ("E", 1.0),
                ("A", 1.0),
                ("I_y", 1.0),
                ("I_z", 1.0),
                ("G", 1.0),
                ("A_sy", 1.0),
                ("A_sz", 1.0),
            ],
        );

        let def = beam_deformation(&f, &fes, &mat).unwrap();
        let s = def.get(0).unwrap().read();
        for g in 0..s.gauss_count() {
            for comp in s.components() {
                let v = s.value(0, g, comp).unwrap();
                assert!(v.abs() < 1e-12, "{comp}({g}) = {v} under a rigid rotation");
            }
        }
    }

    /// The field must carry every DOF of the configuration, said up front
    /// rather than as a missing-component failure deep in the loop.
    #[test]
    fn rejects_missing_dof() {
        let (fes, _a, _b, support) = one_element(2, &[0.0, 0.0], &[1.0, 0.0]);
        // Missing the rotation `r_z`.
        let f = NodeField::from_sub(
            SubNodeField::from_poi1(&support, vec!["u_x".into(), "u_y".into()]).unwrap(),
        );
        let mat = material(
            &fes,
            &[("E", 1.0), ("A", 1.0), ("I", 1.0), ("G", 1.0), ("A_s", 1.0)],
        );
        let err = beam_deformation(&f, &fes, &mat).unwrap_err();
        assert!(format!("{err}").contains("must carry a 'r_z'"));
    }
}
