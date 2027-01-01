//! Internal nodal forces `f = ∫ Bᵀ σ dΩ` of a `Model` — the
//! transpose of the deformation operator `B`, applied to the stress.
//!
//! This is the mechanical generalisation of
//! [`crate::ops::node_field::divergence`](fn@crate::ops::node_field::divergence): where
//! `divergence` scatters `Bᵀ q` of a scalar transport flux to the nodes,
//! `internal_forces` does the same for every behaviour-bearing sub-model, one
//! output component per dual DOF. It is the exact transpose of the geometric
//! deformation producer each physics uses
//! ([`crate::ops::element_field::deformation`](fn@crate::ops::element_field::deformation),
//! [`crate::ops::element_field::beam_deformation`](fn@crate::ops::element_field::beam_deformation)),
//! so continuum solids, bars and beams are all handled — each physics supplies
//! its own `Bᵀ` kernel ([`crate::models::SubModelKind::internal_force_element`]), and
//! this layer only orchestrates the per-zone pairing and aggregation.
//!
//! The state read here is the material-state aggregate produced by
//! [`crate::ops::element_field::behavior::integrate`]. For a **linear** law the result
//! equals `K·u` (the assembled stiffness applied to the solution); a non-linear
//! law departs from that tangent — which is the point of forming the residual
//! from the exact stresses.
//!
//! This is the **internal** half of the balance `Σ f_int = Σ f_ext`; its
//! counterpart is [`crate::ops::node_field::external_forces`](fn@crate::ops::node_field::external_forces),
//! and the gap between the two sums is the residual. Every sub-model is asked
//! for its term — a physics with none on this side simply declares none.

use crate::aggregate::Aggregate;
use crate::containers::element_field::ElementField;
use crate::containers::field::add_partials;
use crate::containers::field::SubField;
use crate::containers::finite_element_space::SubFiniteElementSpace;
use crate::containers::model::{Model, SubModel};
use crate::containers::node_field::NodeField;
use crate::error::{PyrucastError, Result};
use crate::handle::{Handle, ReadGuards};
use crate::models::kernel;
use crate::models::{MatrixLayout, ResidualContribution};

/// Internal nodal forces of `model` — the left side of `Σ f_int = Σ f_ext`.
///
/// The nodal mirror of [`crate::ops::matrix::stiffness`](fn@crate::ops::matrix::stiffness):
/// where that one asks every sub-model for its blocks of `∂r/∂u`, this asks
/// every sub-model for its term of `r` on the internal side, through
/// [`SubModelKind::internal_force_contribution`](crate::models::SubModelKind::internal_force_contribution).
/// A behaviour-bearing domain
/// pairs its state sub-field by FE subspace and integrates its `Bᵀ` kernel
/// cell-by-cell; a sub-model with no term here declares none and is absent from
/// the result. Returns a [`NodeField`] whose components are the contributing
/// sub-models' dual variables; where several terms load the same node — two
/// zones meeting at a seam, a support and the body it holds — their values are
/// **added**, in a single zone over every loaded node.
///
/// Errors: a `solution` on another `Coords` than `model`'s — the sub-models
/// read the solution at their own node numbers, which only mean something
/// inside one `Coords` (« mismatched Coords »).
///
/// ```
/// # use pyrucast::models::symmetry::MaterialSymmetry;
/// # use pyrucast::ops::element_field::StrainMeasure;
/// # use pyrucast::aggregate::Aggregate;
/// # use pyrucast::atoms::{ElementType, Node};
/// # use pyrucast::containers::element_field::ElementField;
/// # use pyrucast::containers::field::SubField;
/// # use pyrucast::containers::finite_element_space::FiniteElementSpace;
/// # use pyrucast::containers::mesh::{Mesh, SubMesh};
/// # use pyrucast::containers::model::Model;
/// # use pyrucast::containers::node_field::NodeField;
/// # use pyrucast::coords::Coords;
/// # use pyrucast::handle::Handle;
/// # use pyrucast::models::tensor::Kinematics;
/// # use pyrucast::ops::{element_field, geom, mesh, node_field};
/// # use pyrucast::ops::model;
/// # let coords = Handle::new(Coords::new(2).unwrap());
/// # let n: Vec<Node> = [[0.0, 0.0], [2.0, 0.0], [0.0, 2.0]]
/// #     .iter().map(|p| Node::create_in(coords.clone(), p).unwrap()).collect();
/// # let mut sm = SubMesh::new(coords.clone(), ElementType::TRI3);
/// # sm.add_cell(&[n[0].id(), n[1].id(), n[2].id()]).unwrap();
/// # let mesh = Mesh::from_submesh(sm);
/// # let fes = FiniteElementSpace::lagrange1(&mesh).unwrap();
/// # let zone = fes.get(0).unwrap();
/// # let support = mesh::poi1_from_nodes(&n).unwrap();
/// // The form that goes through the **model**: every sub-model brings its own
/// // operator there, a bar not having a continuum's Bᵀ.
/// # let model = model::elasticity(&fes, Kinematics::PlaneStress, MaterialSymmetry::Isotropic, StrainMeasure::Linear)?;
/// # let mut s = ElementField::new(&fes,
/// #     vec!["sigma_xx".into(), "sigma_yy".into(), "sigma_xy".into()])?;
/// # s.get(0)?.write().set_uniform("sigma_xx", 100.0)?;
/// # let mat = element_field::material_field(&model, &[("E", 1.0), ("nu", 0.3)])?;
/// # let u = NodeField::empty();
/// let f = node_field::internal_forces(&model, &s, &u, &mat)?;
/// assert_eq!(f.get(0)?.read().components(),
///            &["f_x".to_string(), "f_y".to_string()]);
/// // A solution on another `Coords` shares node numbers, not nodes: refused.
/// # let other = Handle::new(Coords::new(2).unwrap());
/// # let q = Node::create_in(other.clone(), &[0.0, 0.0]).unwrap();
/// # let support_b = mesh::poi1_from_nodes(&[q])?;
/// # let u_b = NodeField::from_submesh(&support_b.get(0)?,
/// #     vec!["u_x".into(), "u_y".into()])?;
/// assert!(node_field::internal_forces(&model, &s, &u_b, &mat).is_err());
/// # Ok::<(), pyrucast::PyrucastError>(())
/// ```
pub fn internal_forces(
    model: &Model,
    state: &ElementField,
    solution: &NodeField,
    materials: &ElementField,
) -> Result<NodeField> {
    crate::coords::ensure_solution_on_model(solution, model)?;
    let mut out = NodeField::empty();
    for sub_h in model {
        // Bound first: the sub-model's guard ends here, and neither the support
        // nor `add_partials` runs under it.
        let contributions = sub_h.read().as_kind().internal_force_contribution();
        for c in contributions {
            let zone = match c {
                ResidualContribution::Relations => relation_forces(sub_h, solution)?,
                ResidualContribution::Computed(layout) => {
                    computed_forces(sub_h, layout, state, solution, materials)?
                }
            };
            out = add_partials(&out, &zone)?;
        }
    }
    // `r = Σ rᵢ` is a **sum**, not a stack: two terms may load the same node in
    // the same component — two materials meeting at a seam, a support and the
    // body it holds — and `add_partials` only adds zones that share a support.
    // The rest is added node by node here, or a reader would see one partial
    // sum.
    out.summed()
}

/// The relations of a constraint applied to the solution.
fn relation_forces(sub_h: &Handle<SubModel>, solution: &NodeField) -> Result<NodeField> {
    let sub = sub_h.read();
    let kind = sub.as_kind();
    let relations = kind.relations().ok_or_else(|| {
        PyrucastError::Message(format!(
            "{}: declares a constraint force but imposes no relation",
            kind.label()
        ))
    })?;
    Ok(relations.internal_forces(solution))
}

/// `Bᵀ` integrated on the block `layout` of a sub-model.
fn computed_forces(
    sub_h: &Handle<SubModel>,
    layout: MatrixLayout,
    state: &ElementField,
    solution: &NodeField,
    materials: &ElementField,
) -> Result<NodeField> {
    // Built before the sub-model is held: it writes the `Coords`.
    let support = SubFiniteElementSpace::nodal_support(&layout.fespaces[0]);

    let sub = sub_h.read();
    let kind = sub.as_kind();
    // The operator resolves what the term reads, exactly as `assemble_kind`
    // resolves the material before asking for a block. The sub-model resolved
    // nothing, which is why its declaration could not fail.
    let fespace = kind.fespace().ok_or_else(|| {
        PyrucastError::Message(format!(
            "{}: declares a computed internal force but no material \
             subspace to integrate it on",
            kind.label()
        ))
    })?;
    let material = materials.sub_for_fespace_with(
        fespace,
        &kind.material_components(),
        kind.optional_material_components(),
    )?;
    // What the term applies `Bᵀ` to: the law's output when there is a law, the
    // primal itself at the Gauss points when there is none. A boundary transfer
    // is of the second kind — its `∫ h·a·N` reads `a`, not a stress. Resolved
    // once for the zone, before the parallel region.
    let names = kind.internal_force_reads();
    let per_point = match kind.as_behavior() {
        Some(_) => state.sub_for_fespace_reading(fespace, &names)?,
        None => kind.residual_input(&layout.fespaces[0], solution)?,
    };
    let guards = ReadGuards::read([&per_point, &material]);
    let (input, mat_zone) = (&guards[0], &guards[1]);
    let refs: Vec<&str> = names.iter().map(String::as_str).collect();
    let lay = input.resolve_components(&refs, "state")?;
    let mat_names = kind.material_components();
    let mat_refs: Vec<&str> = mat_names.iter().map(String::as_str).collect();
    let mat = mat_zone.resolve_components(&mat_refs, "material")?;
    let zone =
        kernel::scatter_to_nodes(&layout.fespaces, &support, layout.dual_vars, |cells, fe| {
            kind.internal_force_element(cells, input, &lay, mat_zone, &mat, fe)
        })?;
    Ok(NodeField::from_sub(zone))
}

// ─── Unit tests ────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use crate::atoms::{ElementType, Node};
    use crate::containers::finite_element_space::FiniteElementSpace;
    use crate::containers::mesh::{Mesh, SubMesh};
    use crate::containers::model::SubModel;
    use crate::containers::node_field::{NodeField, SubNodeField};
    use crate::coords::Coords;
    use crate::models::symmetry::MaterialSymmetry;
    use crate::models::tensor::Kinematics;
    use crate::ops::element_field::behavior::{initial_state, integrate};
    use crate::ops::element_field::material_field;
    use crate::ops::element_field::{deformation, StrainMeasure};

    /// Two QUA4 in two zones, side by side: the node on the seam receives from
    /// both, and the internal forces must **add** them — as `K·u` does. A field
    /// that kept the zones side by side gave the seam one zone's partial sum.
    #[test]
    fn a_seam_between_two_zones_receives_both() {
        let coords = Handle::new(Coords::new(2).unwrap());
        let n: Vec<Node> = [
            [0.0, 0.0],
            [1.0, 0.0],
            [2.0, 0.0],
            [0.0, 1.0],
            [1.0, 1.0],
            [2.0, 1.0],
        ]
        .iter()
        .map(|p| Node::create_in(coords.clone(), p).unwrap())
        .collect();
        let mut left = SubMesh::new(coords.clone(), ElementType::QUA4);
        left.add_cell(&[n[0].id(), n[1].id(), n[4].id(), n[3].id()])
            .unwrap();
        let mut right = SubMesh::new(coords.clone(), ElementType::QUA4);
        right
            .add_cell(&[n[1].id(), n[2].id(), n[5].id(), n[4].id()])
            .unwrap();
        let mut mesh = Mesh::from_submesh(left);
        mesh.add_sub(Handle::new(right)).unwrap();
        let fes = FiniteElementSpace::lagrange1(&mesh).unwrap();
        let model = crate::ops::model::elasticity(
            &fes,
            Kinematics::PlaneStress,
            MaterialSymmetry::Isotropic,
            StrainMeasure::Linear,
        )
        .unwrap();
        let materials = material_field(&model, &[("E", 100.0), ("nu", 0.0)]).unwrap();

        // u_x = 0.01·x²: σ_xx = 1 on the left cell, 3 on the right one.
        let support = Handle::new(SubMesh::poi1_from_nodes(&n).unwrap());
        let mut u = SubNodeField::from_poi1(&support, vec!["u_x".into(), "u_y".into()]).unwrap();
        for node in &n {
            let x = node.position().unwrap()[0];
            u.set_value(node.id(), "u_x", 0.01 * x * x).unwrap();
        }
        let u = NodeField::from_sub(u);
        let strain = deformation(&u, &fes, StrainMeasure::Linear).unwrap();
        let stress = integrate(
            &model,
            &initial_state(&model, &materials).unwrap(),
            &strain,
            &materials,
            None,
        )
        .unwrap();
        let f_int = internal_forces(&model, &stress, &u, &materials).unwrap();
        let ku = (&crate::ops::matrix::stiffness(&model, &materials).unwrap() * &u).unwrap();

        let (fv, kv) = (f_int.view(), ku.view());
        for node in [&n[1], &n[4]] {
            let got = fv.value(node.id(), "f_x").unwrap();
            // +½ from the left cell, −3·½ from the right one.
            assert!((got + 1.0).abs() < 1e-12, "seam f_x = {got}, expected −1");
            assert!((got - kv.value(node.id(), "f_x").unwrap()).abs() < 1e-12);
        }
    }

    /// Elasticity on a single TRI3: for a linear law the internal forces equal
    /// `K·u` applied to the (linear) displacement solution.
    #[test]
    fn elasticity_internal_forces_match_k_times_u() {
        let coords = Handle::new(Coords::new(2).unwrap());
        let a = Node::create_in(coords.clone(), &[0.0, 0.0]).unwrap();
        let b = Node::create_in(coords.clone(), &[1.0, 0.0]).unwrap();
        let c = Node::create_in(coords.clone(), &[0.0, 1.0]).unwrap();
        let mut mesh = Mesh::from_submesh(SubMesh::new(coords.clone(), ElementType::TRI3));
        mesh.add_cell(&[a.id(), b.id(), c.id()]).unwrap();
        let fes = FiniteElementSpace::lagrange1(&mesh).unwrap();

        let mut model = Model::empty();
        model
            .add_sub(Handle::new(
                SubModel::elasticity(
                    fes.get(0).unwrap(),
                    Kinematics::PlaneStress,
                    MaterialSymmetry::Isotropic,
                    StrainMeasure::Linear,
                )
                .unwrap(),
            ))
            .unwrap();
        let materials = material_field(&model, &[("E", 210.0), ("nu", 0.3)]).unwrap();

        // Arbitrary linear displacement field.
        let support =
            Handle::new(SubMesh::poi1_from_nodes(&[a.clone(), b.clone(), c.clone()]).unwrap());
        let mut u = SubNodeField::from_poi1(&support, vec!["u_x".into(), "u_y".into()]).unwrap();
        for (n, x, y) in [(&a, 0.0, 0.0), (&b, 1.0, 0.0), (&c, 0.0, 1.0)] {
            u.set_value(n.id(), "u_x", 0.02 * x - 0.01 * y).unwrap();
            u.set_value(n.id(), "u_y", 0.005 * x + 0.03 * y).unwrap();
        }
        let u = NodeField::from_sub(u);

        // f_int = ∫ Bᵀ σ  vs  K·u.
        let strain = deformation(&u, &fes, StrainMeasure::Linear).unwrap();
        let stress = integrate(
            &model,
            &initial_state(&model, &materials).unwrap(),
            &strain,
            &materials,
            None,
        )
        .unwrap();
        let f_int = internal_forces(&model, &stress, &u, &materials).unwrap();

        let k = crate::ops::matrix::stiffness(&model, &materials).unwrap();
        let ku = (&k * &u).unwrap();

        let fv = f_int.view();
        let kv = ku.view();
        let tol = 1e-9;
        for nid in [a.id(), b.id(), c.id()] {
            for comp in ["f_x", "f_y"] {
                let got = fv.value(nid, comp).unwrap();
                let want = kv.value(nid, comp).unwrap();
                assert!((got - want).abs() < tol, "{comp}@{nid:?}: {got} ≠ {want}");
            }
        }
    }

    /// A solid's internal forces **are** the divergence of its stress tensor:
    /// the model operator and the purely geometric one
    /// give the same numbers, node by node. That is what justifies only one of the
    /// two knowing the mechanics.
    #[test]
    fn internal_forces_are_the_divergence_of_the_stress() {
        let coords = Handle::new(Coords::new(2).unwrap());
        let a = Node::create_in(coords.clone(), &[0.0, 0.0]).unwrap();
        let b = Node::create_in(coords.clone(), &[1.0, 0.0]).unwrap();
        let c = Node::create_in(coords.clone(), &[0.0, 1.0]).unwrap();
        let mut mesh = Mesh::from_submesh(SubMesh::new(coords.clone(), ElementType::TRI3));
        mesh.add_cell(&[a.id(), b.id(), c.id()]).unwrap();
        let fes = FiniteElementSpace::lagrange1(&mesh).unwrap();

        let mut model = Model::empty();
        model
            .add_sub(Handle::new(
                SubModel::elasticity(
                    fes.get(0).unwrap(),
                    Kinematics::PlaneStrain,
                    MaterialSymmetry::Isotropic,
                    StrainMeasure::Linear,
                )
                .unwrap(),
            ))
            .unwrap();
        let materials = material_field(&model, &[("E", 70.0), ("nu", 0.25)]).unwrap();

        let support =
            Handle::new(SubMesh::poi1_from_nodes(&[a.clone(), b.clone(), c.clone()]).unwrap());
        let mut u = SubNodeField::from_poi1(&support, vec!["u_x".into(), "u_y".into()]).unwrap();
        for (n, x, y) in [(&a, 0.0, 0.0), (&b, 1.0, 0.0), (&c, 0.0, 1.0)] {
            u.set_value(n.id(), "u_x", 0.03 * x + 0.01 * y).unwrap();
            u.set_value(n.id(), "u_y", -0.02 * x + 0.04 * y).unwrap();
        }
        let u = NodeField::from_sub(u);

        let strain = deformation(&u, &fes, StrainMeasure::Linear).unwrap();
        let stress = integrate(
            &model,
            &initial_state(&model, &materials).unwrap(),
            &strain,
            &materials,
            None,
        )
        .unwrap();

        let via_model = internal_forces(&model, &stress, &u, &materials).unwrap();
        let via_divergence = crate::ops::node_field::divergence(&stress, "sigma").unwrap();

        let m = via_model.view();
        let d = via_divergence.view();
        let tol = 1e-12;
        for nid in [a.id(), b.id(), c.id()] {
            for (force, div) in [("f_x", "div_sigma_x"), ("f_y", "div_sigma_y")] {
                assert!((m.value(nid, force).unwrap() - d.value(nid, div).unwrap()).abs() < tol);
            }
        }
    }

    /// The sub-models read the solution at their own node numbers: a solution
    /// on another `Coords` shares those numbers, not the nodes — refused.
    #[test]
    fn internal_forces_refuse_a_solution_on_another_coords() {
        let coords = Handle::new(Coords::new(2).unwrap());
        let a = Node::create_in(coords.clone(), &[0.0, 0.0]).unwrap();
        let b = Node::create_in(coords.clone(), &[1.0, 0.0]).unwrap();
        let c = Node::create_in(coords.clone(), &[0.0, 1.0]).unwrap();
        let mut mesh = Mesh::from_submesh(SubMesh::new(coords, ElementType::TRI3));
        mesh.add_cell(&[a.id(), b.id(), c.id()]).unwrap();
        let fes = FiniteElementSpace::lagrange1(&mesh).unwrap();

        let mut model = Model::empty();
        model
            .add_sub(Handle::new(
                SubModel::elasticity(
                    fes.get(0).unwrap(),
                    Kinematics::PlaneStrain,
                    MaterialSymmetry::Isotropic,
                    StrainMeasure::Linear,
                )
                .unwrap(),
            ))
            .unwrap();
        let materials = material_field(&model, &[("E", 70.0), ("nu", 0.25)]).unwrap();
        let state = initial_state(&model, &materials).unwrap();

        let support =
            Handle::new(SubMesh::poi1_from_nodes(&[a.clone(), b.clone(), c.clone()]).unwrap());
        let u = NodeField::from_sub(
            SubNodeField::from_poi1(&support, vec!["u_x".into(), "u_y".into()]).unwrap(),
        );
        // The solution's own Coords: nothing refused.
        assert!(internal_forces(&model, &state, &u, &materials).is_ok());

        // Another Coords: the same node numbers name other nodes.
        let other = Handle::new(Coords::new(2).unwrap());
        let support_b = Handle::new(
            SubMesh::poi1_from_nodes(&[
                Node::create_in(other.clone(), &[0.0, 0.0]).unwrap(),
                Node::create_in(other.clone(), &[1.0, 0.0]).unwrap(),
                Node::create_in(other, &[0.0, 1.0]).unwrap(),
            ])
            .unwrap(),
        );
        let u_b = NodeField::from_sub(
            SubNodeField::from_poi1(&support_b, vec!["u_x".into(), "u_y".into()]).unwrap(),
        );
        let err = internal_forces(&model, &state, &u_b, &materials).unwrap_err();
        assert!(err.to_string().contains("mismatched Coords"), "{err}");
    }

    /// Bar (truss): a pure axial stretch gives the equilibrating end forces
    /// `f_A = −N c`, `f_B = +N c` with `N = E·A·ε` along the bar axis.
    #[test]
    fn truss_internal_forces_are_equilibrating_end_forces() {
        let (e, area, dx, dy) = (100.0, 3.0, 3.0, 4.0);
        let coords = Handle::new(Coords::new(2).unwrap());
        let a = Node::create_in(coords.clone(), &[0.0, 0.0]).unwrap();
        let b = Node::create_in(coords.clone(), &[dx, dy]).unwrap();
        let mut mesh = Mesh::from_submesh(SubMesh::new(coords.clone(), ElementType::SEG2));
        mesh.add_cell(&[a.id(), b.id()]).unwrap();
        let fes = FiniteElementSpace::lagrange1(&mesh).unwrap();

        let mut model = Model::empty();
        model
            .add_sub(Handle::new(
                SubModel::truss(
                    fes.get(0).unwrap(),
                    crate::ops::element_field::StrainMeasure::Linear,
                )
                .unwrap(),
            ))
            .unwrap();
        let materials = material_field(&model, &[("E", e), ("A", area)]).unwrap();

        let len = (dx * dx + dy * dy).sqrt();
        let c = [dx / len, dy / len];
        // u = ε·L along the axis at B, zero at A ⇒ axial strain ε.
        let eps = 0.01;
        let support = Handle::new(SubMesh::poi1_from_nodes(&[a.clone(), b.clone()]).unwrap());
        let mut u = SubNodeField::from_poi1(&support, vec!["u_x".into(), "u_y".into()]).unwrap();
        u.set_value(a.id(), "u_x", 0.0).unwrap();
        u.set_value(a.id(), "u_y", 0.0).unwrap();
        u.set_value(b.id(), "u_x", eps * len * c[0]).unwrap();
        u.set_value(b.id(), "u_y", eps * len * c[1]).unwrap();
        let u = NodeField::from_sub(u);

        let strain = deformation(&u, &fes, StrainMeasure::Linear).unwrap();
        let stress = integrate(
            &model,
            &initial_state(&model, &materials).unwrap(),
            &strain,
            &materials,
            None,
        )
        .unwrap();
        let f_int = internal_forces(&model, &stress, &u, &materials).unwrap();

        let n = e * area * eps; // axial force
        let fv = f_int.view();
        let tol = 1e-9;
        assert!((fv.value(a.id(), "f_x").unwrap() + n * c[0]).abs() < tol);
        assert!((fv.value(a.id(), "f_y").unwrap() + n * c[1]).abs() < tol);
        assert!((fv.value(b.id(), "f_x").unwrap() - n * c[0]).abs() < tol);
        assert!((fv.value(b.id(), "f_y").unwrap() - n * c[1]).abs() < tol);
    }
}
