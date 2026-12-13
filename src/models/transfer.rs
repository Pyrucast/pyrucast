//! The exchange law `h(a − b)` — what a boundary and an interface share.
//!
//! One law, two situations, and the only difference is **which side of the
//! equals sign the far medium lives on**:
//!
//! | | the far side is… | where it goes |
//! |---|---|---|
//! | [boundary](crate::models::boundary_transfer) | a **datum** (an ambient value) | the right-hand side, `h·a_ext ∫N dΓ` |
//! | [interface](crate::models::interface_transfer) | an **unknown** (the other mesh's field) | the matrix, as a coupling block |
//!
//! The off-diagonal block *is* the right-hand side made implicit. That is why
//! the two physics share this module rather than each carrying a copy of
//! `∫NᵢNⱼ`: the boundary kernel is the interface kernel with both sides on the
//! same cell.
//!
//! ## What is transferred is the caller's to say
//!
//! Neither physics knows what it transports. It is given a list of variables —
//! the same shape [`embedded`](crate::models::embedded) and
//! [`contact`](crate::models::contact) take, the two other laws that tie meshes
//! together — each paired with the dual row the model it couples into declares
//! for it, and everything else follows from it:
//!
//! ```text
//! transferred  (dual)  material   behaviour input     behaviour output
//! "T"          q       h_T        T      / jump_T     flux_T
//! "c_H2"       j_H2    h_c_H2     c_H2   / jump_c_H2  flux_c_H2
//! "u_x"        f_x     h_u_x      u_x    / jump_u_x   flux_u_x
//! ```
//!
//! One coefficient per transferred quantity, named after it. A surface exchange
//! on displacements is then a **Winkler elastic foundation**, and an interface
//! one a joint of finite stiffness — neither needed a line of new physics.
//!
//! ## When *not* to use it on displacements
//!
//! Tying two surfaces by making `h` large is a penalty method, and a
//! [`Mpc`](crate::models::mpc) does it exactly, without degrading the
//! conditioning. The test is where the number comes from: **if `h` comes from a
//! measurement this is physics; if `h` was chosen "large enough", it wanted a
//! constraint.**

use crate::containers::element_field::SubElementField;
use crate::containers::model::{Model, SubModel};
use crate::error::{PyrucastError, Result};
use crate::models::kernel::{value_matrix, MAX_CELL_NODES};
use crate::models::{KernelCell, Physics};

/// The material component carrying the exchange coefficient of one transferred
/// quantity — `h_T`, `h_c_H2`, `h_u_x`.
///
/// Derived, not tabulated: the name is not known until the caller says what is
/// transferred.
///
/// ```
/// # use pyrucast::models::transfer;
/// // The name is not tabulated: it follows from what the caller carries.
/// assert_eq!(transfer::coefficient_name("T"), "h_T");
/// assert_eq!(transfer::coefficient_name("c_H2"), "h_c_H2");
/// ```
pub fn coefficient_name(primal: &str) -> String {
    format!("h_{primal}")
}

/// The behaviour **output** component of one transferred quantity: the exchanged
/// flux density `h·(a − b)`.
///
/// ```
/// # use pyrucast::models::transfer;
/// // The law's **output**: the exchanged flux density.
/// assert_eq!(transfer::flux_name("T"), "flux_T");
/// ```
pub fn flux_name(primal: &str) -> String {
    format!("flux_{primal}")
}

/// The **ambient** of one transferred quantity across a boundary: the far-field
/// value `a_ext` the exchange drives towards, named after the quantity —
/// `a_ext_T`, `a_ext_c_H2`.
///
/// It is a material component like the coefficient beside it, and **required**
/// for the same reason `T_inf` is required of radiation: the term
/// `∫ h·a_ext·N` exists whether or not anyone remembers it, and a forgotten
/// ambient silently reads as zero.
///
/// ```
/// # use pyrucast::models::transfer;
/// assert_eq!(transfer::ambient_name("T"), "a_ext_T");
/// ```
pub fn ambient_name(primal: &str) -> String {
    format!("a_ext_{primal}")
}

/// The behaviour **input** component of an interface law: the jump of one
/// transferred quantity across it, `a₁ − a₂`.
///
/// A boundary law needs no such name — its input is the field itself, the far
/// side being a datum rather than a second unknown.
///
/// ```
/// # use pyrucast::models::transfer;
/// // An interface law's **input**: the jump a₁ − a₂. A border law does not
/// // need it — its input is the field itself.
/// assert_eq!(transfer::jump_name("T"), "jump_T");
/// ```
pub fn jump_name(primal: &str) -> String {
    format!("jump_{primal}")
}

/// The `'static` singleton slice of one nature, so a physics whose nature is
/// **stored** can still answer [`SubModelKind::physics`](crate::models::SubModelKind::physics)
/// without the trait
/// having to hand out owned data.
///
/// A transfer law's nature cannot be deduced from its variable names, which the
/// caller chooses freely; it is read once from the model it couples into (see
/// `target_pairs`) and kept. There are finitely many natures, and each has
/// exactly one slice.
///
/// ```
/// # use pyrucast::models::transfer;
/// # use pyrucast::models::Physics;
/// // A transfer law's kind does not follow from the variable names, which the
/// // caller picks: it comes from the target, is kept, then given back here as
/// // a `'static` slice.
/// assert_eq!(transfer::physics_slice(Physics::Thermal), &[Physics::Thermal]);
/// ```
pub fn physics_slice(physics: Physics) -> &'static [Physics] {
    match physics {
        Physics::Mechanical => &[Physics::Mechanical],
        Physics::Thermal => &[Physics::Thermal],
        Physics::Constraint => &[Physics::Constraint],
        Physics::Other => &[Physics::Other],
        Physics::Diffusion => &[Physics::Diffusion],
        Physics::Radiation => &[Physics::Radiation],
        Physics::Contact => &[Physics::Contact],
        Physics::Acoustic => &[Physics::Acoustic],
    }
}

/// The natures of a constraint: [`Constraint`](Physics::Constraint) first,
/// then the nature of the physics it constrains when it constrains a single
/// one.
///
/// A Dirichlet on `u_x` is a mechanical constraint: `model.filter(Mechanical)`
/// must hand it over with the elasticity it pins, or the mechanical part of a
/// coupled model would come out singular. A relation tying the unknowns of two
/// physics (`None`) belongs to neither — no single-physics sub-problem could
/// solve it — and stays a bare constraint. `Constraint` heads the slice so that
/// whoever reads a constraint's primary nature still reads that.
///
/// ```
/// # use pyrucast::models::transfer;
/// # use pyrucast::models::Physics;
/// assert_eq!(
///     transfer::constraint_physics(Some(Physics::Mechanical)),
///     &[Physics::Constraint, Physics::Mechanical]
/// );
/// // A relation across two physics belongs to neither.
/// assert_eq!(transfer::constraint_physics(None), &[Physics::Constraint]);
/// ```
pub fn constraint_physics(target: Option<Physics>) -> &'static [Physics] {
    match target {
        None | Some(Physics::Constraint | Physics::Contact) => &[Physics::Constraint],
        Some(Physics::Mechanical) => &[Physics::Constraint, Physics::Mechanical],
        Some(Physics::Thermal) => &[Physics::Constraint, Physics::Thermal],
        Some(Physics::Other) => &[Physics::Constraint, Physics::Other],
        Some(Physics::Diffusion) => &[Physics::Constraint, Physics::Diffusion],
        Some(Physics::Radiation) => &[Physics::Constraint, Physics::Radiation],
        Some(Physics::Acoustic) => &[Physics::Constraint, Physics::Acoustic],
    }
}

/// The single nature of the physics a term acts on, read from its `target`: the
/// owner of each of the `primals`, which must all agree.
///
/// `None` when the primals belong to several physics, or to none of `target`'s
/// sub-models — a constraint then carries no nature beyond
/// [`Constraint`](Physics::Constraint) (see [`constraint_physics`]), and a
/// transfer is refused ([`target_pairs`]). Read once, at construction.
pub(crate) fn constrained_physics<'a>(
    target: &Model,
    primals: impl IntoIterator<Item = &'a str>,
) -> Option<Physics> {
    let mut nature: Option<Physics> = None;
    for primal in primals {
        let found = owner_physics(target, |sub| {
            sub.as_kind().primal_vars().iter().any(|p| p == primal)
        })?;
        match nature {
            Some(first) if first != found => return None,
            _ => nature = Some(found),
        }
    }
    nature
}

/// The nature of the first sub-model of `target` that `owns` a row — what a
/// term writing into another physics' rows inherits instead of declaring.
///
/// Only the head of [`physics()`](crate::models::SubModelKind::physics) is
/// taken: a radiation declares `[Thermal, Radiation]`, and what couples into it
/// is thermal. Read once, at construction — never at assembly.
pub(crate) fn owner_physics(target: &Model, owns: impl Fn(&SubModel) -> bool) -> Option<Physics> {
    target.into_iter().find_map(|h| {
        let sub = h.read();
        owns(&sub).then(|| sub.as_kind().physics()[0])
    })
}

/// The `(primal, dual)` pair of `variable`, its dual read from `target`, the
/// model a term acts on ([`Model::dual_of`]).
///
/// The caller names the variable and nothing more: the dual row is a fact of
/// the physics already declared, not something to type again. A variable
/// `target` does not declare is refused here, rather than building a term
/// coupled to nothing — a singular matrix, with nothing to point at.
pub(crate) fn component_of(
    label: &str,
    target: &Model,
    variable: &str,
) -> Result<(String, String)> {
    let dual = target.dual_of(variable).ok_or_else(|| {
        PyrucastError::Message(format!(
            "{label}: `{variable}` is not an unknown of the model it acts on — it declares {:?}",
            target.primal_vars()
        ))
    })?;
    Ok((variable.to_string(), dual))
}

/// The pairs of the `variables` a term transfers ([`component_of`]), and the one
/// physics of `target` they all belong to ([`constrained_physics`]): a term
/// carries a single nature, which `model.filter(…)` selects it by.
///
/// Errors on an empty list — a law that transfers nothing has no matrix to
/// assemble and no coefficient to read —, on a variable `target` does not
/// declare, and on variables of several physics.
pub(crate) fn target_pairs(
    label: &str,
    target: &Model,
    variables: &[String],
) -> Result<(Vec<(String, String)>, Physics)> {
    if variables.is_empty() {
        return Err(PyrucastError::Message(format!(
            "{label}: nothing to transfer — give at least one variable, e.g. [\"T\"] for a \
             thermal exchange or [\"u_x\", \"u_y\"] for an elastic one"
        )));
    }
    let pairs = variables
        .iter()
        .map(|v| component_of(label, target, v))
        .collect::<Result<Vec<_>>>()?;
    let physics =
        constrained_physics(target, variables.iter().map(String::as_str)).ok_or_else(|| {
            PyrucastError::Message(format!(
                "{label}: {variables:?} belong to several physics — a term carries a single \
                 nature, build one per physics"
            ))
        })?;
    Ok((pairs, physics))
}

/// `ke += sign · ∫_Γ Nᵢ h_v Nⱼ dΓ` for each transferred pair `v`, one uncoupled
/// sub-block per pair: [`value_matrix`] with `c = sign · h_v`.
///
/// The four blocks of an interface come from this one function: the two diagonal
/// ones with `sign = +1`, the two off-diagonal ones with `sign = −1`. A boundary
/// term is the diagonal case alone.
///
/// `ke` is laid out [`NodesThenVars`](crate::containers::matrix::DofOrdering),
/// so a node's variables are contiguous. Quantities do **not** couple to each
/// other — heat crossing a joint does not drive hydrogen across it — which is
/// why only the diagonal in the variable index is written.
///
/// An off-diagonal block of an interface integrates on its **row** cell: the
/// facing cell has the same element type and its node `k` faces node `k`, so its
/// shape values at a Gauss point are the row cell's. The four blocks are thus
/// integrated identically, which is what makes them sum to a consistent operator.
///
/// ```
/// # use pyrucast::aggregate::Aggregate;
/// # use pyrucast::atoms::{ElementType, Node};
/// # use pyrucast::containers::element_field::SubElementField;
/// # use pyrucast::containers::field::SubField;
/// # use pyrucast::containers::finite_element_space::FiniteElementSpace;
/// # use pyrucast::containers::matrix::{DofOrdering, Symmetry};
/// # use pyrucast::containers::mesh::{Mesh, SubMesh};
/// # use pyrucast::coords::Coords;
/// # use pyrucast::handle::Handle;
/// # use pyrucast::models::kernel::assemble_block;
/// # use pyrucast::models::transfer;
/// # let coords = Handle::new(Coords::new(2).unwrap());
/// # let n: Vec<Node> = [[0.0, 0.0], [1.0, 0.0]]
/// #     .iter().map(|p| Node::create_in(coords.clone(), p).unwrap()).collect();
/// # let mut sm = SubMesh::new(coords.clone(), ElementType::SEG2);
/// # sm.add_cell(&[n[0].id(), n[1].id()]).unwrap();
/// # let fes = FiniteElementSpace::lagrange1(&Mesh::from_submesh(sm)).unwrap();
/// # let zone = fes.get(0).unwrap();
/// # let support = pyrucast::containers::mesh::SubMesh::to_poi1(&zone.read().submesh());
/// # let mat = Handle::new(SubElementField::from_uniform_per_component(
/// #     zone.clone(), vec!["h_T".into()], &[2.0]).unwrap());
/// # use pyrucast::models::ElementLayout;
/// // One `h_<primal>` coefficient per transferred pair, in the order
/// // `material_components` declares — here only one, hence the identity.
/// let lay = ElementLayout {
///     material: vec![0], optional_material: vec![], state: vec![],
/// };
/// // h ∫ Nᵢ Nⱼ dΓ, on the segment.
/// let block = assemble_block(
///     std::slice::from_ref(&zone), &support, &support,
///     vec!["q".into()], vec!["T".into()], DofOrdering::NodesThenVars, Symmetry::Full,
///     &mat, None,
///     |cells, m, _s, ke| {
///         transfer::exchange_matrix(&cells[0], m, &lay.material, 1.0, ke);
///         Ok(())
///     },
/// )?;
/// // The entries sum to h × the segment's length.
/// let total: f64 = block.iter_entries()?.into_iter().map(|(_, _, _, _, v)| v).sum();
/// assert!((total - 2.0).abs() < 1e-12);
/// # Ok::<(), pyrucast::PyrucastError>(())
/// ```
pub fn exchange_matrix(
    cell: &KernelCell,
    material: &SubElementField,
    coefficients: &[u32],
    sign: f64,
    ke: &mut [f64],
) {
    let geom = &cell.geom;
    // One coefficient `h_<primal>` per transferred pair, resolved once for the
    // zone. Taken as a slice rather than read off the whole material layout: a
    // boundary transfer also declares its ambient there, and the exchange is
    // not the only term that reads material.
    let h = |g: usize, comp: u32| sign * material.row(geom.cell, g)[comp as usize];
    // A single pair, the common case, is laid out as `value_matrix` writes.
    if let &[comp] = coefficients {
        value_matrix(cell, |g| h(g, comp), ke);
        return;
    }
    // Several pairs interleave in `ke`: each sub-block is integrated apart, then
    // placed on the diagonal of its variable.
    let (n, m) = (geom.n_nodes, coefficients.len());
    let mut block = [0.0_f64; MAX_CELL_NODES * MAX_CELL_NODES];
    let block = &mut block[..n * n];
    for (v, &comp) in coefficients.iter().enumerate() {
        block.fill(0.0);
        value_matrix(cell, |g| h(g, comp), block);
        for i in 0..n {
            for j in 0..n {
                ke[(i * m + v) * n * m + j * m + v] += block[i * n + j];
            }
        }
    }
}
