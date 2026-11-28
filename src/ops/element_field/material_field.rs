use crate::aggregate::Aggregate;
use crate::containers::element_field::{ElementField, SubElementField};
use crate::containers::field::SubField;
use crate::containers::model::{Model, SubModel};
use crate::error::{PyrucastError, Result};
use crate::handle::Handle;

/// Build the material [`SubElementField`] of a single material-hungry
/// sub-model from uniform `(component, value)` pairs.
///
/// Every component the physics reads is kept when supplied: the **required**
/// ones (`material_components`) in declaration order, then the **optional**
/// ones (`optional_material_components`, e.g. `alpha` for thermal expansion).
/// Any other pair is dropped. A missing component is not an error here: the
/// reader that needs it says so when it reads (`element_layout`,
/// `zone_layout`, `resolve_components`) — a law may give it instead. Errors if
/// `sub` needs no material (e.g. `Dirichlet`), or reads none of the pairs: a
/// zone carries at least one component, and [`material_field`] skips such a
/// sub-model instead.
///
/// ```
/// # use pyrucast::models::symmetry::MaterialSymmetry;
/// # use pyrucast::ops::element_field::StrainMeasure;
/// # use pyrucast::aggregate::Aggregate;
/// # use pyrucast::atoms::{ElementType, Node};
/// # use pyrucast::containers::field::SubField;
/// # use pyrucast::containers::finite_element_space::FiniteElementSpace;
/// # use pyrucast::containers::mesh::{Mesh, SubMesh};
/// # use pyrucast::containers::model::Model;
/// # use pyrucast::coords::Coords;
/// # use pyrucast::handle::Handle;
/// # use pyrucast::models::tensor::Kinematics;
/// # use pyrucast::models::RelationSense;
/// # use pyrucast::ops::{element_field, mesh};
/// # use pyrucast::ops::model;
/// # let coords = Handle::new(Coords::new(2).unwrap());
/// # let n: Vec<Node> = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]
/// #     .iter().map(|p| Node::create_in(coords.clone(), p).unwrap()).collect();
/// # let mut sm = SubMesh::new(coords.clone(), ElementType::TRI3);
/// # sm.add_cell(&[n[0].id(), n[1].id(), n[2].id()]).unwrap();
/// # let fes = FiniteElementSpace::lagrange1(&Mesh::from_submesh(sm)).unwrap();
/// # let impose = mesh::poi1_from_nodes(&n[..1]).unwrap();
/// let meca = model::elasticity(&fes, Kinematics::PlaneStress, MaterialSymmetry::Isotropic, StrainMeasure::Linear)?;
/// // What the physics reads is kept, the **required** components first and
/// // the **optional** ones — `alpha`, the expansion — after them. The rest is
/// // discarded.
/// let m = element_field::sub_material_field(
///     &meca.get(0)?.read(),
///     &[("E", 210e3), ("nu", 0.3), ("alpha", 1.2e-5), ("inconnu", 1.0)])?;
/// assert_eq!(m.components(),
///            &["E".to_string(), "nu".to_string(), "alpha".to_string()]);
/// // A missing component is left to the reader that needs it: a law may give it.
/// let sans_nu = element_field::sub_material_field(&meca.get(0)?.read(), &[("E", 210e3)])?;
/// assert_eq!(sans_nu.components(), &["E".to_string()]);
/// # let cible = pyrucast::ops::model::heat_conduction(&fes, MaterialSymmetry::Isotropic).unwrap();
/// // A constraint has no matter to receive.
/// let appui = model::dirichlet(&impose, &cible, "T",
///                              RelationSense::Equality)?;
/// assert!(element_field::sub_material_field(
///     &appui.get(0)?.read(), &[]).is_err());
/// # Ok::<(), pyrucast::PyrucastError>(())
/// ```
pub fn sub_material_field(
    sub: &SubModel,
    components_and_values: &[(&str, f64)],
) -> Result<SubElementField> {
    let fespace = sub.material_fespace().ok_or_else(|| {
        PyrucastError::Message("material_field: this sub-model does not need material data".into())
    })?;
    let required = sub
        .material_components()
        .expect("material_fespace().is_some() ⇒ material_components() is Some");
    let optional = sub.optional_material_components();
    let mut components: Vec<String> = Vec::with_capacity(required.len() + optional.len());
    let mut values: Vec<f64> = Vec::with_capacity(required.len() + optional.len());
    for req in &required {
        if let Some((_, v)) = components_and_values.iter().find(|(c, _)| *c == req) {
            components.push(req.clone());
            values.push(*v);
        }
    }
    // Optional components: kept only when the caller supplies them.
    //
    // No guard against a name that is *also* required: there is none in the
    // crate, and there should not be. Drucker-Prager's cone slope briefly
    // collided with the thermal `alpha` and was renamed `friction` instead —
    // because a slot that means two things is the bug, and silently letting one
    // meaning win would only have hidden it. A future collision surfaces as
    // `duplicate component name`, which is the right way to find out.
    for opt in optional {
        if let Some((_, v)) = components_and_values.iter().find(|(c, _)| c == opt) {
            components.push((*opt).to_string());
            values.push(*v);
        }
    }
    if components.is_empty() {
        return Err(PyrucastError::Message(format!(
            "material_field: this physics reads none of the given components (it reads \
             {required:?}, and optionally {optional:?})"
        )));
    }
    SubElementField::from_uniform_per_component(fespace, components, &values)
}

/// Whether `sub` reads any of the components of `components_and_values`,
/// required or optional.
fn reads_any(sub: &SubModel, components_and_values: &[(&str, f64)]) -> bool {
    let required = sub.material_components().unwrap_or_default();
    let optional = sub.optional_material_components();
    components_and_values
        .iter()
        .any(|(c, _)| required.iter().any(|r| r == c) || optional.contains(c))
}

/// Build a material [`ElementField`] applying the same uniform
/// `(component, value)` pairs to **every** material-hungry sub-model of
/// `model`. Sub-models that need no material (`Dirichlet`, …), or that read
/// none of the given components, are skipped.
/// Two sub-models on one subspace that both read a component — `rho`, for a
/// heat capacity and for a mass — share one zone there, since a subspace
/// carries each component in one zone.
///
/// ```
/// # use pyrucast::models::symmetry::MaterialSymmetry;
/// # use pyrucast::aggregate::Aggregate;
/// # use pyrucast::atoms::{ElementType, Node};
/// # use pyrucast::containers::field::SubField;
/// # use pyrucast::containers::finite_element_space::FiniteElementSpace;
/// # use pyrucast::containers::mesh::{Mesh, SubMesh};
/// # use pyrucast::containers::model::Model;
/// # use pyrucast::coords::Coords;
/// # use pyrucast::handle::Handle;
/// # use pyrucast::models::tensor::Kinematics;
/// # use pyrucast::models::RelationSense;
/// # use pyrucast::ops::{element_field, mesh};
/// # use pyrucast::ops::model;
/// # let coords = Handle::new(Coords::new(2).unwrap());
/// # let n: Vec<Node> = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]
/// #     .iter().map(|p| Node::create_in(coords.clone(), p).unwrap()).collect();
/// # let mut sm = SubMesh::new(coords.clone(), ElementType::TRI3);
/// # sm.add_cell(&[n[0].id(), n[1].id(), n[2].id()]).unwrap();
/// # let fes = FiniteElementSpace::lagrange1(&Mesh::from_submesh(sm)).unwrap();
/// # let impose = mesh::poi1_from_nodes(&n[..1]).unwrap();
/// # let cible = pyrucast::ops::model::heat_conduction(&fes, MaterialSymmetry::Isotropic).unwrap();
/// // The same values for **every** sub-model that asks for matter; those that
/// // want none are skipped without an error.
/// let modele = model::heat_conduction(&fes, MaterialSymmetry::Isotropic)?.union(
///     &model::dirichlet(&impose, &cible, "T",
///                       RelationSense::Equality)?)?;
/// assert_eq!(modele.len(), 2);
/// let mat = element_field::material_field(&modele, &[("k", 1.0)])?;
/// assert_eq!(mat.len(), 1); // la conduction seule
/// # Ok::<(), pyrucast::PyrucastError>(())
/// ```
pub fn material_field(
    model: &Model,
    components_and_values: &[(&str, f64)],
) -> Result<ElementField> {
    let mut out = ElementField::empty();
    for h in model {
        let opt_sub = {
            let sub = h.read();
            if sub.material_fespace().is_none() || !reads_any(&sub, components_and_values) {
                None
            } else {
                Some(sub_material_field(&sub, components_and_values)?)
            }
        };
        if let Some(sub) = opt_sub {
            add_material_zone(&mut out, sub)?;
        }
    }
    Ok(out)
}

/// Build a material [`ElementField`] with a **per-sub-model** uniform
/// `(component, value)` list.
///
/// `per_sub_model.len()` must equal `model.len()`. An empty
/// slot (`&[]`) skips that sub-model — typical for `Dirichlet` —, as does a list
/// it reads none of. Two
/// sub-models on one subspace that both read a component share one zone there,
/// and must then give it the same value.
///
/// ```
/// # use pyrucast::models::symmetry::MaterialSymmetry;
/// # use pyrucast::ops::element_field::StrainMeasure;
/// # use pyrucast::aggregate::Aggregate;
/// # use pyrucast::atoms::{ElementType, Node};
/// # use pyrucast::containers::field::SubField;
/// # use pyrucast::containers::finite_element_space::FiniteElementSpace;
/// # use pyrucast::containers::mesh::{Mesh, SubMesh};
/// # use pyrucast::containers::model::Model;
/// # use pyrucast::coords::Coords;
/// # use pyrucast::handle::Handle;
/// # use pyrucast::models::tensor::Kinematics;
/// # use pyrucast::models::RelationSense;
/// # use pyrucast::ops::{element_field, mesh};
/// # use pyrucast::ops::model;
/// # let coords = Handle::new(Coords::new(2).unwrap());
/// # let n: Vec<Node> = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]
/// #     .iter().map(|p| Node::create_in(coords.clone(), p).unwrap()).collect();
/// # let mut sm = SubMesh::new(coords.clone(), ElementType::TRI3);
/// # sm.add_cell(&[n[0].id(), n[1].id(), n[2].id()]).unwrap();
/// # let fes = FiniteElementSpace::lagrange1(&Mesh::from_submesh(sm)).unwrap();
/// # let impose = mesh::poi1_from_nodes(&n[..1]).unwrap();
/// // One list **per sub-model**, when two physics live together and do not
/// // expect the same constants.
/// let modele = model::heat_conduction(&fes, MaterialSymmetry::Isotropic)?
///     .union(&model::elasticity(&fes, Kinematics::PlaneStress, MaterialSymmetry::Isotropic, StrainMeasure::Linear)?)?;
/// let mat = element_field::material_field_per_sub_model(
///     &modele, &[&[("k", 1.0)], &[("E", 210e3), ("nu", 0.3)]])?;
/// assert_eq!(mat.len(), 2);
/// assert_eq!(mat.get(0)?.read().components(), &["k".to_string()]);
/// // Exactly as many are needed as there are sub-models.
/// assert!(element_field::material_field_per_sub_model(
///     &modele, &[&[("k", 1.0)]]).is_err());
/// # Ok::<(), pyrucast::PyrucastError>(())
/// ```
pub fn material_field_per_sub_model(
    model: &Model,
    per_sub_model: &[&[(&str, f64)]],
) -> Result<ElementField> {
    let n = model.len();
    if per_sub_model.len() != n {
        return Err(PyrucastError::Message(format!(
            "material_field_per_sub_model: {} list(s) supplied for {} sub-model(s)",
            per_sub_model.len(),
            n
        )));
    }
    let mut out = ElementField::empty();
    for (i, h) in model.iter().enumerate() {
        let spec = per_sub_model[i];
        if spec.is_empty() || !reads_any(&h.read(), spec) {
            continue;
        }
        let sub = sub_material_field(&h.read(), spec)?;
        add_material_zone(&mut out, sub)?;
    }
    Ok(out)
}

/// Add one sub-model's material `zone` to `out`. Zones of `out` on the same
/// subspace that share a component with it — a conduction and an elasticity
/// both reading `rho` — are fused with it, the shared values having to agree:
/// a subspace carries each component in one zone, and each sub-model still
/// finds every component it reads in one zone. Zones with nothing in common
/// stay side by side.
fn add_material_zone(out: &mut ElementField, zone: SubElementField) -> Result<()> {
    let support = zone.support();
    let shared: Vec<usize> = out
        .iter()
        .enumerate()
        .filter(|(_, h)| {
            let held = h.read();
            held.support().same_object(&support)
                && zone
                    .components()
                    .iter()
                    .any(|c| held.component_index(c).is_some())
        })
        .map(|(i, _)| i)
        .collect();
    if shared.is_empty() {
        return out.add_sub(Handle::new(zone));
    }
    let mut group = ElementField::empty();
    for &i in &shared {
        group.push(out.get(i)?);
    }
    group.push(Handle::new(zone));
    let fused = crate::ops::element_field::consolidate(&group)?.get(0)?;
    // The fused zone takes the place of the first it absorbs.
    let mut rebuilt = ElementField::empty();
    for (i, h) in out.iter().enumerate() {
        if i == shared[0] {
            rebuilt.push(fused.clone());
        } else if !shared.contains(&i) {
            rebuilt.push(h.clone());
        }
    }
    *out = rebuilt;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::atoms::ElementType;
    use crate::atoms::Node;
    use crate::atoms::NodeId;
    use crate::containers::field::SubField;
    use crate::containers::finite_element_space::FiniteElementSpace;
    use crate::containers::matrix::Matrix;
    use crate::containers::mesh::{Mesh, SubMesh};
    use crate::coords::Coords;
    use crate::handle::Handle;
    use crate::models::symmetry::MaterialSymmetry;
    use crate::ops::element_field::StrainMeasure;

    /// HC on a single SEG2 (+ optional Dirichlet on the left node).
    /// Returns (coords, a_id, b_id, model).
    fn seg2_heat_model(
        length: f64,
        dirichlet_at_left: bool,
    ) -> (Handle<Coords>, NodeId, NodeId, Model) {
        let coords = Handle::new(Coords::new(1).unwrap());
        let a = Node::create_in(coords.clone(), &[0.0]).unwrap();
        let b = Node::create_in(coords.clone(), &[length]).unwrap();
        let mut mesh = Mesh::from_submesh(SubMesh::new(coords.clone(), ElementType::SEG2));
        mesh.add_cell(&[a.id(), b.id()]).unwrap();
        let fes = FiniteElementSpace::lagrange1(&mesh).unwrap();
        let mut model = Model::empty();
        model
            .add_sub(Handle::new(
                SubModel::heat_conduction(fes.get(0).unwrap(), MaterialSymmetry::Isotropic)
                    .unwrap(),
            ))
            .unwrap();
        if dirichlet_at_left {
            let imposed =
                Mesh::from_submesh(SubMesh::poi1_from_nodes(std::slice::from_ref(&a)).unwrap());
            model
                .add_sub(Handle::new(
                    SubModel::dirichlet(&imposed, &model, "T", Default::default()).unwrap(),
                ))
                .unwrap();
        }
        (coords, a.id(), b.id(), model)
    }

    fn single_hc_sub() -> (Handle<Coords>, SubModel) {
        let coords = Handle::new(Coords::new(1).unwrap());
        let a = Node::create_in(coords.clone(), &[0.0]).unwrap();
        let b = Node::create_in(coords.clone(), &[1.0]).unwrap();
        let mut mesh = Mesh::from_submesh(SubMesh::new(coords.clone(), ElementType::SEG2));
        mesh.add_cell(&[a.id(), b.id()]).unwrap();
        let fes = FiniteElementSpace::lagrange1(&mesh).unwrap();
        let hc =
            SubModel::heat_conduction(fes.get(0).unwrap(), MaterialSymmetry::Isotropic).unwrap();
        (coords, hc)
    }

    // ── sub_material_field ──────────────────────────────────────────────

    #[test]
    fn sub_uniform_per_component() {
        let (_cfg, hc) = single_hc_sub();
        let sub = hc.material_fespace().unwrap();
        let mat = sub_material_field(&hc, &[("k", 2.5)]).unwrap();
        let n_g = sub.read().gauss_count();
        for g in 0..n_g {
            assert!((mat.value(0, g, "k").unwrap() - 2.5).abs() < 1e-12);
        }
    }

    #[test]
    fn sub_errors_on_dirichlet() {
        let coords = Handle::new(Coords::new(1).unwrap());
        let a = Node::create_in(coords.clone(), &[0.0]).unwrap();
        let imposed =
            Mesh::from_submesh(SubMesh::poi1_from_nodes(std::slice::from_ref(&a)).unwrap());
        // The target the support constrains: it reads its dual there and checks its
        // variable.
        let b = Node::create_in(coords.clone(), &[1.0]).unwrap();
        let mut sm = SubMesh::new(coords.clone(), crate::atoms::ElementType::SEG2);
        sm.add_cell(&[a.id(), b.id()]).unwrap();
        let fes = crate::containers::finite_element_space::FiniteElementSpace::lagrange1(
            &Mesh::from_submesh(sm),
        )
        .unwrap();
        let cible = crate::ops::model::heat_conduction(&fes, MaterialSymmetry::Isotropic).unwrap();
        let dir = SubModel::dirichlet(&imposed, &cible, "T", Default::default()).unwrap();
        assert!(sub_material_field(&dir, &[("k", 1.0)]).is_err());
    }

    /// Nothing the physics reads: no zone to build for the sub-model alone,
    /// and no zone in `material_field`, which skips it.
    #[test]
    fn a_sub_model_reading_none_of_the_names_gets_no_zone() {
        let (_cfg, hc) = single_hc_sub();
        let err = sub_material_field(&hc, &[("E", 1.0)]).unwrap_err();
        assert!(
            format!("{err}").contains("reads none of the given components"),
            "{err}"
        );
        let (_c, _a, _b, model) = seg2_heat_model(1.0, false);
        assert_eq!(material_field(&model, &[("E", 1.0)]).unwrap().len(), 0);
    }

    /// A required component left out is the reader's to name, when it reads.
    #[test]
    fn a_missing_required_component_is_left_to_the_reader() {
        let (_c, _a, _b, model) = seg2_heat_model(1.0, false);
        // `rho` is optional for conduction; `k`, required, is not given.
        let materials = material_field(&model, &[("rho", 1.0)]).unwrap();
        assert_eq!(
            materials.get(0).unwrap().read().components(),
            &["rho".to_string()]
        );
        let err = crate::ops::matrix::stiffness(&model, &materials).unwrap_err();
        assert!(format!("{err}").contains('k'), "unexpected error: {err}");
    }

    #[test]
    fn sub_filters_extra_components() {
        let (_cfg, hc) = single_hc_sub();
        // `k` required; `rho`/`cp` optional (heat-capacity) kept because
        // supplied; a genuinely unknown component is dropped.
        let mat = sub_material_field(
            &hc,
            &[("k", 2.0), ("rho", 7.0), ("cp", 9.0), ("bogus", 1.0)],
        )
        .unwrap();
        assert_eq!(
            mat.components(),
            &["k".to_string(), "rho".to_string(), "cp".to_string()]
        );
        assert!((mat.value(0, 0, "k").unwrap() - 2.0).abs() < 1e-12);
        assert!((mat.value(0, 0, "rho").unwrap() - 7.0).abs() < 1e-12);
        assert!(mat.value(0, 0, "bogus").is_err());
    }

    // ── optional material components (e.g. elasticity `alpha`) ──────────────

    /// Elasticity on a single TRI3 (plane stress).
    fn single_elasticity_sub() -> (Handle<Coords>, SubModel) {
        use crate::models::tensor::Kinematics;
        let coords = Handle::new(Coords::new(2).unwrap());
        let a = Node::create_in(coords.clone(), &[0.0, 0.0]).unwrap();
        let b = Node::create_in(coords.clone(), &[1.0, 0.0]).unwrap();
        let c = Node::create_in(coords.clone(), &[0.0, 1.0]).unwrap();
        let mut mesh = Mesh::from_submesh(SubMesh::new(coords.clone(), ElementType::TRI3));
        mesh.add_cell(&[a.id(), b.id(), c.id()]).unwrap();
        let fes = FiniteElementSpace::lagrange1(&mesh).unwrap();
        let el = SubModel::elasticity(
            fes.get(0).unwrap(),
            Kinematics::PlaneStress,
            MaterialSymmetry::Isotropic,
            StrainMeasure::Linear,
        )
        .unwrap();
        (coords, el)
    }

    #[test]
    fn optional_alpha_kept_when_supplied() {
        let (_cfg, el) = single_elasticity_sub();
        let mat = sub_material_field(&el, &[("E", 210e9), ("nu", 0.3), ("alpha", 1.2e-5)]).unwrap();
        assert_eq!(
            mat.components(),
            &["E".to_string(), "nu".to_string(), "alpha".to_string()]
        );
        assert!((mat.value(0, 0, "alpha").unwrap() - 1.2e-5).abs() < 1e-18);
    }

    #[test]
    fn optional_alpha_absent_is_valid() {
        let (_cfg, el) = single_elasticity_sub();
        // No alpha ⇒ plain elastic material, still valid (alpha never required).
        let mat = sub_material_field(&el, &[("E", 210e9), ("nu", 0.3)]).unwrap();
        assert_eq!(mat.components(), &["E".to_string(), "nu".to_string()]);
        assert!(mat.value(0, 0, "alpha").is_err());
    }

    #[test]
    fn unknown_component_still_dropped_with_optionals() {
        let (_cfg, el) = single_elasticity_sub();
        // "bogus" is neither required nor optional ⇒ dropped; alpha kept.
        let mat = sub_material_field(
            &el,
            &[("E", 1.0), ("nu", 0.2), ("alpha", 3.0), ("bogus", 7.0)],
        )
        .unwrap();
        assert_eq!(
            mat.components(),
            &["E".to_string(), "nu".to_string(), "alpha".to_string()]
        );
        assert!(mat.value(0, 0, "bogus").is_err());
    }

    // ── material_field (uniform over the whole model) ───────────────────

    #[test]
    fn uniform_skips_dirichlet_and_assembles() {
        let (_cfg, a_id, b_id, model) = seg2_heat_model(2.0, true);
        let materials = material_field(&model, &[("k", 1.5)]).unwrap();
        assert_eq!(materials.len(), 1, "only the HC slot is present");

        let k: Matrix = crate::ops::matrix::stiffness(&model, &materials).unwrap();
        let tol = 1e-12;
        let expected = 1.5 / 2.0;
        assert!((k.get(a_id, "q", a_id, "T").unwrap() - expected).abs() < tol);
        assert!((k.get(b_id, "q", b_id, "T").unwrap() - expected).abs() < tol);
    }

    // ── material_field_per_sub_model ────────────────────────────────────

    #[test]
    fn per_sub_model_two_zones() {
        let coords = Handle::new(Coords::new(1).unwrap());
        let n0 = Node::create_in(coords.clone(), &[0.0]).unwrap();
        let n1 = Node::create_in(coords.clone(), &[1.0]).unwrap();
        let n2 = Node::create_in(coords.clone(), &[2.0]).unwrap();
        let mut mesh = Mesh::empty();
        let sm_a = {
            let mut sm = SubMesh::new(coords.clone(), ElementType::SEG2);
            sm.add_cell(&[n0.id(), n1.id()]).unwrap();
            Handle::new(sm)
        };
        let sm_b = {
            let mut sm = SubMesh::new(coords.clone(), ElementType::SEG2);
            sm.add_cell(&[n1.id(), n2.id()]).unwrap();
            Handle::new(sm)
        };
        mesh.add_sub(sm_a).unwrap();
        mesh.add_sub(sm_b).unwrap();
        let fes = FiniteElementSpace::lagrange1(&mesh).unwrap();

        let mut model = Model::empty();
        model
            .add_sub(Handle::new(
                SubModel::heat_conduction(fes.get(0).unwrap(), MaterialSymmetry::Isotropic)
                    .unwrap(),
            ))
            .unwrap();
        let imposed =
            Mesh::from_submesh(SubMesh::poi1_from_nodes(std::slice::from_ref(&n0)).unwrap());
        model
            .add_sub(Handle::new(
                SubModel::dirichlet(&imposed, &model, "T", Default::default()).unwrap(),
            ))
            .unwrap();
        model
            .add_sub(Handle::new(
                SubModel::heat_conduction(fes.get(1).unwrap(), MaterialSymmetry::Isotropic)
                    .unwrap(),
            ))
            .unwrap();

        // Slot lengths must match sub_model_count (3): HC, Dirichlet (skip), HC.
        let materials = material_field_per_sub_model(
            &model,
            &[
                &[("k", 1.0)], // zone A
                &[],           // Dirichlet — skip
                &[("k", 4.0)], // zone B
            ],
        )
        .unwrap();
        assert_eq!(materials.len(), 2, "only the two HC slots are present");

        let k = crate::ops::matrix::stiffness(&model, &materials).unwrap();
        let tol = 1e-12;
        let v = |i: NodeId, j: NodeId| k.get(i, "q", j, "T").unwrap();
        // n1 is shared between the two zones, so diagonal = 1.0 + 4.0 = 5.0.
        assert!((v(n0.id(), n0.id()) - 1.0).abs() < tol);
        assert!((v(n1.id(), n1.id()) - 5.0).abs() < tol);
        assert!((v(n2.id(), n2.id()) - 4.0).abs() < tol);
    }

    #[test]
    fn per_sub_model_length_mismatch_errors() {
        let (_cfg, _, _, model) = seg2_heat_model(1.0, true);
        // Model has 2 sub-models ; only 1 spec ⇒ error.
        let res = material_field_per_sub_model(&model, &[&[("k", 1.0)]]);
        assert!(res.is_err());
        let msg = format!("{}", res.unwrap_err());
        assert!(msg.contains("1") && msg.contains("2"));
    }

    /// Heat conduction and plane-stress elasticity on one TRI3 subspace: two
    /// physics that may both read `rho`.
    fn thermo_mechanical_model() -> Model {
        use crate::models::tensor::Kinematics;
        let coords = Handle::new(Coords::new(2).unwrap());
        let n: Vec<Node> = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]
            .iter()
            .map(|p| Node::create_in(coords.clone(), p).unwrap())
            .collect();
        let mut mesh = Mesh::from_submesh(SubMesh::new(coords, ElementType::TRI3));
        mesh.add_cell(&[n[0].id(), n[1].id(), n[2].id()]).unwrap();
        let fes = FiniteElementSpace::lagrange1(&mesh).unwrap();
        let mut model = Model::empty();
        for sub in [
            SubModel::heat_conduction(fes.get(0).unwrap(), MaterialSymmetry::Isotropic).unwrap(),
            SubModel::elasticity(
                fes.get(0).unwrap(),
                Kinematics::PlaneStress,
                MaterialSymmetry::Isotropic,
                StrainMeasure::Linear,
            )
            .unwrap(),
        ] {
            model.add_sub(Handle::new(sub)).unwrap();
        }
        model
    }

    #[test]
    fn two_physics_reading_one_component_share_one_zone() {
        let model = thermo_mechanical_model();
        let pairs = [
            ("k", 1.0),
            ("rho", 2.0),
            ("cp", 3.0),
            ("E", 4.0),
            ("nu", 0.3),
        ];
        let mat = material_field(&model, &pairs).unwrap();
        // `rho` once on the subspace, in the zone both physics read.
        assert_eq!(mat.len(), 1);
        crate::ops::element_field::check_unique_component_per_support(&mat).unwrap();
        let z = mat.get(0).unwrap();
        for c in ["k", "rho", "cp", "E", "nu"] {
            assert!(z.read().component_index(c).is_some(), "{c}");
        }
        // Without a shared component, each physics keeps its own zone.
        let apart =
            material_field_per_sub_model(&model, &[&[("k", 1.0)], &[("E", 4.0), ("nu", 0.3)]])
                .unwrap();
        assert_eq!(apart.len(), 2);
        // One component, one value on a subspace.
        let msg = material_field_per_sub_model(
            &model,
            &[
                &[("k", 1.0), ("rho", 2.0), ("cp", 3.0)],
                &[("E", 4.0), ("nu", 0.3), ("rho", 7.0)],
            ],
        )
        .unwrap_err()
        .to_string();
        assert!(msg.contains("rho"), "{msg}");
    }
}
