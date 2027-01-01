//! Python wrappers for [`crate::ops::element_field`] — the operators that
//! produce an `ElementField`.

use crate::handle::Handle;
use crate::ops::element_field::{StrainMeasure, StressMeasure};
use crate::py::element_field::{PyElementField, PySubElementField};
use crate::py::finite_element_space::PyFiniteElementSpace;
use crate::py::model::{PyModel, PySubModel};
use crate::py::node_field::PyNodeField;
use pyo3::exceptions::PyTypeError;
use pyo3::prelude::*;
use pyrucast_macros::py_op;

/// Fuse the zones of `field` that lie on the same FE subspace into one.
///
/// The counterpart of `|`, which leaves zones with distinct components side by
/// side and refuses two zones carrying the same component on one subspace. This
/// is how material zones built physics by physics on one shared FE space (`k`
/// for heat, `E`, `nu`, `alpha` for mechanics) become a single material field
/// that every physics reads.
///
/// # Parameters
///
/// - `field`: the field to consolidate.
///
/// # Returns
///
/// A new `ElementField`, one zone per FE subspace carrying the union of the
/// components; `field` itself is left untouched.
///
/// # Raises
///
/// `RuntimeError` if two zones on one subspace carry the same component.
#[py_op(method_on = PyElementField)]
#[cfg_attr(feature = "stub-gen", pyo3_stub_gen::derive::gen_stub_pyfunction)]
#[pyfunction]
#[pyo3(name = "consolidate_element")]
pub fn consolidate(field: PyRef<PyElementField>) -> PyResult<PyElementField> {
    Ok(PyElementField {
        inner: crate::ops::element_field::consolidate(&field.inner)?,
    })
}

/// Restrict `field` to the cells of `fespace`, keeping the components found there.
///
/// Same cells and same finite-element definition: a cell of `fespace` takes
/// the values of `field` at its Gauss points when a zone of `field` holds that
/// cell (same nodes in the same order) under the same definition: same element
/// type, interpolation and quadrature. A zone of another definition is not
/// read. To move a field to another definition, interpolate it from the nodes
/// (`pyrucast.element_field.interp_to_gauss`) or integrate it cell by cell
/// (`pyrucast.element_field.cell_integral`). The part of a field `f` on a mesh
/// `part` is `f.restrict(f.support().restrict(part))`.
///
/// A zone takes the components of the zones of `field` that hold at least one
/// of its cells: a zone of `field` sharing no cell with the subspace, or of
/// another definition, adds nothing to it. The test is on the cells, not on
/// the values: a component that is `0.0` everywhere stays.
///
/// # Parameters
///
/// - `field`: the field to read.
/// - `fespace`: the subspaces the result lies on.
///
/// # Returns
///
/// A new `ElementField` with at most one zone per subspace of `fespace`, each
/// subspace once; a subspace sharing no cell with `field` gives none. A cell a
/// zone of `field` does not hold gets `0.0` for its components; for each
/// component, the first zone holding the cell and carrying it wins. An empty
/// field gives an empty field, and so does a `fespace` on another `Coords`.
#[py_op(method_on = PyElementField)]
#[cfg_attr(feature = "stub-gen", pyo3_stub_gen::derive::gen_stub_pyfunction)]
#[pyfunction]
#[pyo3(name = "restrict_element")]
pub fn restrict(
    field: PyRef<PyElementField>,
    fespace: PyRef<PyFiniteElementSpace>,
) -> PyElementField {
    PyElementField {
        inner: crate::ops::element_field::restrict(&field.inner, &fespace.inner),
    }
}

/// Read `field` on the subspaces **and the components** of `target`.
///
/// Same cells and same finite-element definition. Zone by zone of `target`,
/// `field` is read as `pyrucast.element_field.restrict` reads it, on the zone's
/// subspace and with the zone's components: those `target` lacks are dropped,
/// those no zone of `field` gives at its cells are created at `0.0`. Every
/// zone of `target` gets its zone. The result combines with `target` directly
/// by the arithmetic operators (`target + f.restrict_like(target)`), even
/// when `field` lies on other subspaces of the same cells.
///
/// # Parameters
///
/// - `field`: the field to read.
/// - `target`: the field whose zones, subspaces and components the result
///   takes.
///
/// # Returns
///
/// A new `ElementField` zone for zone like `target`. A cell takes the values
/// of `field` only from a zone of the same definition holding it, `0.0`
/// otherwise. An empty field gives an empty field.
#[py_op(method_on = PyElementField)]
#[cfg_attr(feature = "stub-gen", pyo3_stub_gen::derive::gen_stub_pyfunction)]
#[pyfunction]
#[pyo3(name = "restrict_like_element")]
pub fn restrict_like(
    field: PyRef<PyElementField>,
    target: PyRef<PyElementField>,
) -> PyElementField {
    PyElementField {
        inner: crate::ops::element_field::restrict_like(&field.inner, &target.inner),
    }
}

/// Gradient `∇f` of a field at the nodes, at the Gauss points of `fespace`.
///
/// `∇f = Σ_i f_i ∇N_i`, evaluated at each Gauss point, cell by cell. The
/// operator is geometric and knows no physics. A node the field does not
/// define reads zero. The rank of each component is read off the names:
///
/// | the field carries | the gradient has |
/// |---|---|
/// | a vector `u`: `u_x, u_y` (and `u_z` in 3-D), in any order | its tensor `grad_u_ij = ∂u_i/∂x_j`, row by row: `grad_u_xx, grad_u_xy, grad_u_yx, grad_u_yy`; on an axisymmetric space, also the circumferential (hoop) term `grad_u_zz = u_x / r` |
/// | any other component, as `T` | one component per axis: `grad_T_x, grad_T_y` |
///
/// A scalar gradient feeds `pyrucast.element_field.integrate_behavior` (heat
/// conduction reads `grad_T_*`); a vector gradient is a tensor that
/// `pyrucast.element_field.tensor_dot`, `pyrucast.element_field.tensor_ddot`
/// and `pyrucast.node_field.divergence` read under the name `grad_u`.
///
/// # Parameters
///
/// - `field`: the field to differentiate, at the nodes.
/// - `fespace`: the FE space whose cells and Gauss points to use.
///
/// # Returns
///
/// An `ElementField` on `fespace`: the scalar and tensor components above,
/// the circumferential terms last.
///
/// # Raises
///
/// `RuntimeError` on a `HERMITE3` or `MODEL_EMBEDDED` subspace, whose field one
/// value per node does not interpolate, on a degenerate cell, or if `field`
/// stands on another `Coords` than `fespace` — a node number only means
/// something inside one `Coords`.
#[py_op(method_on = PyNodeField)]
#[cfg_attr(feature = "stub-gen", pyo3_stub_gen::derive::gen_stub_pyfunction)]
#[pyfunction]
pub fn gradient(
    field: PyRef<PyNodeField>,
    fespace: PyRef<PyFiniteElementSpace>,
) -> PyResult<PyElementField> {
    let ef = crate::ops::element_field::gradient(&field.inner, &fespace.inner)?;
    Ok(PyElementField { inner: ef })
}

/// Deformation of a displacement field `u` at the Gauss points of `fespace`.
///
/// With `H = ∇u` and `F = I + H`, the measure is one of:
///
/// | measure | formula | components |
/// |---|---|---|
/// | `"linear"` (default) | `ε = ½(H + Hᵀ)` | `eps_xx`, `eps_xy`, … (tensor convention) |
/// | `"gradient"` (`"F"`) | `F = I + H` | every `F_ij`, row by row |
/// | `"green_lagrange"` | `E = ½(FᵀF − I)` | `E_xx`, `E_xy`, … |
/// | `"right_cauchy_green"` (`"C"`) | `C = FᵀF` | `C_xx`, … |
/// | `"left_cauchy_green"` (`"b"`) | `b = FFᵀ` | `b_xx`, … |
/// | `"hencky"` (`"log"`) | `½ ln C` | `H_xx`, … |
/// | `"euler_almansi"` (`"almansi"`) | `e = ½(I − b⁻¹)` | `e_xx`, … |
/// | `"jacobian"` (`"J"`) | `J = det F` | `J` alone |
///
/// A symmetric measure gives one component `<prefix>_<ai><aj>` per independent
/// entry `i ≤ j`; the gradient `F`, not symmetric, gives them all. The linear
/// measure is in tensor convention, `eps_xy = ½(∂u_x/∂y + ∂u_y/∂x)`, not the
/// engineering shear `γ`.
///
/// # Parameters
///
/// - `u`: the displacement, at the nodes; exactly one component per spatial
///   axis, taken in order as the displacement along x, y, z.
/// - `fespace`: the FE space whose cells and Gauss points to use.
/// - `measure`: the measure to compute, a name or its alias from the table.
///
/// # Returns
///
/// An `ElementField` on `fespace` with the components of the measure. In 2-D
/// the out-of-plane entry `<prefix>_zz` is appended (but to `J`): in the plane
/// the displacement does not deform that direction (`eps_zz = 0`, `F_zz = 1`);
/// on an axisymmetric space it is the hoop entry, built on `H_θθ = u_r / r`.
///
/// # Raises
///
/// - `RuntimeError` if `u` does not carry one component per spatial axis, on
///   a `HERMITE3` or `MODEL_EMBEDDED` subspace, on a degenerate cell, or if
///   `u` stands on another `Coords` than `fespace` — a node number only means
///   something inside one `Coords`.
/// - `ValueError` for an unknown `measure`.
///
/// # Notes
///
/// Nothing is checked at the Gauss point: a degenerate transformation
/// (`det F = 0`) gives non-finite values for Hencky and Almansi. Only
/// `"jacobian"` sees an inverted cell, where `J ≤ 0` at one of its points:
/// `C = FᵀF` stays positive definite when `F` changes sign.
#[cfg_attr(feature = "stub-gen", pyo3_stub_gen::derive::gen_stub_pyfunction)]
#[pyfunction]
#[pyo3(signature = (u, fespace, measure=StrainMeasure::Linear))]
pub fn deformation(
    u: PyRef<PyNodeField>,
    fespace: PyRef<PyFiniteElementSpace>,
    measure: StrainMeasure,
) -> PyResult<PyElementField> {
    let ef = crate::ops::element_field::deformation(&u.inner, &fespace.inner, measure)?;
    Ok(PyElementField { inner: ef })
}

/// Interpolate a field at the nodes to the Gauss points of `fespace`.
///
/// `f(ξ_g) = Σ_i f_i N_i(ξ_g)`: values, not derivatives — typically to carry a
/// nodal temperature to the Gauss points before
/// `pyrucast.element_field.thermal_strain`. A node the field does not define
/// reads zero.
///
/// # Parameters
///
/// - `field`: the field to interpolate, at the nodes.
/// - `fespace`: the FE space whose cells and Gauss points to use.
///
/// # Returns
///
/// An `ElementField` on `fespace` with the components of `field`, one value per
/// cell and Gauss point.
///
/// # Raises
///
/// `RuntimeError` on a `HERMITE3` or `MODEL_EMBEDDED` subspace, whose field one
/// value per node does not interpolate, or if `field` stands on another
/// `Coords` than `fespace` — a node number only means something inside one
/// `Coords`.
#[py_op(method_on = PyNodeField)]
#[cfg_attr(feature = "stub-gen", pyo3_stub_gen::derive::gen_stub_pyfunction)]
#[pyfunction]
pub fn interp_to_gauss(
    field: PyRef<PyNodeField>,
    fespace: PyRef<PyFiniteElementSpace>,
) -> PyResult<PyElementField> {
    let ef = crate::ops::element_field::interp_to_gauss(&field.inner, &fespace.inner)?;
    Ok(PyElementField { inner: ef })
}

/// Thermal strain `ε_th = α·(T − t_ref)` of every zone of `model` that dilates.
///
/// The strain of free dilation at the Gauss points, for uncoupled
/// thermomechanics, written as each law reads its strain: its layout is the one
/// `pyrucast.element_field.strain` gives that law — normal components `α·ΔT`,
/// zero shears, and in 2-D the out-of-plane `eps_zz` —, so subtracting it from
/// that strain gives the mechanical strain `ε(u) − ε_th`. No coupling is done
/// here: the thermal load and the stress `σ = D:(ε − ε_th)` are built from the
/// other operators.
///
/// The model gives, law by law:
///
/// - the strain measure the law reads, `linear`, `green_lagrange` or `hencky`:
///   the dilation of stretch `1 + α·ΔT` is given exactly in it — `α·ΔT`,
///   `½((1 + α·ΔT)² − 1)`, `ln(1 + α·ΔT)` — under its names (`eps_*`, `E_*`,
///   `H_*`);
/// - its kinematics: in 2-D `eps_zz` dilates in plane strain and on a body of
///   revolution (the hoop), and is zero in plane stress, where the law solves
///   its own out-of-plane strain.
///
/// # Parameters
///
/// - `model`: the laws whose thermal strain to build.
/// - `temperature`: a field at the Gauss points carrying `"T"`, for instance
///   from `pyrucast.element_field.interp_to_gauss`.
/// - `materials`: the material field; `alpha` is read on each law's FE space,
///   an optional component of the continuum laws next to `E` and `nu`.
///   `pyrucast.element_field.material_field` drops a name no law declares: a
///   misspelt `alpha` gives no dilation, not an error.
/// - `t_ref`: the reference temperature, where the strain is zero.
///
/// # Returns
///
/// An `ElementField` with one zone per law that dilates: a continuum law
/// (elasticity, plasticity, damage) whose material gives `alpha`. Every other
/// sub-model contributes no zone; when nothing dilates the field is empty, and
/// subtracting it changes nothing.
///
/// # Raises
///
/// - `RuntimeError` if `temperature` lacks `"T"` on the FE space of a zone that
///   dilates.
#[cfg_attr(feature = "stub-gen", pyo3_stub_gen::derive::gen_stub_pyfunction)]
#[pyfunction]
pub fn thermal_strain(
    model: PyRef<PyModel>,
    temperature: PyRef<PyElementField>,
    materials: PyRef<PyElementField>,
    t_ref: f64,
) -> PyResult<PyElementField> {
    let ef = crate::ops::element_field::thermal_strain(
        &model.inner,
        &temperature.inner,
        &materials.inner,
        t_ref,
    )?;
    Ok(PyElementField { inner: ef })
}

/// Convert `stress` to the measure `target`, point by point.
///
/// This is how the Lagrangian stress a law writes in large strains becomes the
/// first Piola–Kirchhoff stress `pyrucast.node_field.internal_forces` reads, or
/// the Cauchy stress of the results. A bar is recognised by its axial second
/// Piola–Kirchhoff force `S_n`: `"pk1"` turns it into the nominal force vector
/// `P_x, P_y(, P_z) = S_n F t₀`, `"cauchy"` into the true force `n = λ S_n`.
///
/// # Parameters
///
/// - `stress`: the stress to convert. Its measure is recognised by its names,
///   one per zone: `sigma_*`, `tau_*`, `P_*`, `S_*` or `T_*`.
/// - `gradient`: the deformation gradient `F_xx, F_xy, …` at the same points, as
///   `pyrucast.element_field.deformation(u, fespace, "gradient")` produces it.
/// - `target`: the measure wanted:
///   - `"cauchy"`: `sigma_*`, the true stress;
///   - `"kirchhoff"`: `tau_* = J sigma_*`;
///   - `"pk1"`: `P_*`, the nominal stress `F S`, not symmetric;
///   - `"pk2"`: `S_*`, dual of Green–Lagrange;
///   - `"hencky"`: `T_*`, dual of the Hencky strain, what a law reading Hencky
///     writes.
///
/// # Returns
///
/// An `ElementField` with the components of `target`.
///
/// # Raises
///
/// - `RuntimeError` if a zone of `stress` carries no measure in full — none
///   of `sigma_*`, `tau_*`, `P_*`, `S_*`, `T_*` nor a bar's `S_n`, or only
///   part of one; every in-plane component of a measure is required, all six
///   for a symmetric measure in 3-D.
/// - `RuntimeError` if a zone of `stress` carries several measures, which
///   leaves the conversion ambiguous: pass them in separate fields.
/// - `RuntimeError` if `stress` is a bar's zone — `S_n` alone — and `target`
///   is neither `pk2`, `pk1` nor `cauchy`: a bar carries a force along its
///   axis, no other measure.
/// - `RuntimeError` if `gradient` has no zone on the FE space of a zone of
///   `stress`, or lacks a component `F_*` there.
/// - `ValueError` for an unknown `target`.
#[cfg_attr(feature = "stub-gen", pyo3_stub_gen::derive::gen_stub_pyfunction)]
#[pyfunction]
pub fn stress_measure(
    stress: PyRef<PyElementField>,
    gradient: PyRef<PyElementField>,
    target: StressMeasure,
) -> PyResult<PyElementField> {
    let ef = crate::ops::element_field::stress_measure(&stress.inner, &gradient.inner, target)?;
    Ok(PyElementField { inner: ef })
}

/// Turn the material axes of `field` with the part, by the rotation of `F`.
///
/// The axes `V1*` (and `V2*` in 3-D) are turned by the rotation `R` of the
/// polar decomposition `F = R U` at each point, `v = R v₀`, hence `k = R k₀ Rᵀ`.
/// Every other component is copied as it is: the material is the same, only its
/// axes follow the rotation. This is what a conduction or a diffusion computed on
/// the deformed part reads.
///
/// # Parameters
///
/// - `field`: the material field at the Gauss points.
/// - `gradient`: the deformation gradient `F_*`, as
///   `pyrucast.element_field.deformation(u, fespace, "gradient")` produces it on
///   the **reference** configuration.
///
/// # Returns
///
/// A new `ElementField`. A zone without axes (an isotropic material) comes back
/// as it is, shared.
///
/// # Raises
///
/// `RuntimeError` if a zone carries part of the axes only, or if `gradient`
/// has no zone on the FE space of a zone of `field`, or lacks a component
/// `F_*` there.
#[cfg_attr(feature = "stub-gen", pyo3_stub_gen::derive::gen_stub_pyfunction)]
#[pyfunction]
pub fn rotate_frame(
    field: PyRef<PyElementField>,
    gradient: PyRef<PyElementField>,
) -> PyResult<PyElementField> {
    let ef = crate::ops::element_field::rotate_frame(&field.inner, &gradient.inner)?;
    Ok(PyElementField { inner: ef })
}

/// Single contraction `A·B` of two tensors, at every Gauss point.
///
/// `(A·B)_ij = Σ_k A_ik B_kj`. Each tensor is read off its names: `A_xx, A_xy, A_yy` is symmetric, read
/// whole when `A_yx` is there too. In 2-D, `A_zz` is required on an
/// axisymmetric space and read on a plane one when the field carries it; an
/// absent `A_zz` counts as 0. The fields are paired by FE subspace: one zone
/// per subspace both carry, in the order of `a`.
///
/// # Parameters
///
/// - `a`, `b`: the fields carrying the two tensors; they may be the same field.
/// - `a_prefix`, `b_prefix`: the names of the tensors, `A` and `B`.
/// - `prefix`: the name of the product.
///
/// # Returns
///
/// A new `ElementField`: the whole tensor `prefix`, row by row (`p_xx, p_xy,
/// p_yx, p_yy` in 2-D, nine components in 3-D), followed by `p_zz` when both
/// tensors carry their `zz` term. The order of the operands counts.
///
/// # Raises
///
/// `RuntimeError` if, on a subspace both fields carry, a zone does not carry its
/// tensor, or several zones could.
#[cfg_attr(feature = "stub-gen", pyo3_stub_gen::derive::gen_stub_pyfunction)]
#[pyfunction]
pub fn tensor_dot(
    a: PyRef<PyElementField>,
    b: PyRef<PyElementField>,
    a_prefix: &str,
    b_prefix: &str,
    prefix: &str,
) -> PyResult<PyElementField> {
    let ef = crate::ops::element_field::tensor_dot(&a.inner, &b.inner, a_prefix, b_prefix, prefix)?;
    Ok(PyElementField { inner: ef })
}

/// Double contraction `A:B` of two tensors, at every Gauss point.
///
/// `A:B = Σ_ij A_ij B_ij`. The tensors are read and the fields paired as in
/// `pyrucast.element_field.tensor_dot`. An off-diagonal term stored once in a
/// symmetric tensor stands for two entries, so it counts twice; the `zz` terms
/// count when both tensors carry them. The trace of `A` is `A:I`, with `I` a
/// uniform field carrying `I_xx = I_yy = I_zz = 1` and `I_xy = 0`.
///
/// # Parameters
///
/// - `a`, `b`: the fields carrying the two tensors; they may be the same field.
/// - `a_prefix`, `b_prefix`: the names of the tensors, `A` and `B`.
///
/// # Returns
///
/// A new `ElementField` with the single component `"tensor_ddot"`. `A:B = B:A`:
/// the operands may come in either order.
///
/// # Raises
///
/// `RuntimeError` if, on a subspace both fields carry, a zone does not carry its
/// tensor, or several zones could.
#[cfg_attr(feature = "stub-gen", pyo3_stub_gen::derive::gen_stub_pyfunction)]
#[pyfunction]
pub fn tensor_ddot(
    a: PyRef<PyElementField>,
    b: PyRef<PyElementField>,
    a_prefix: &str,
    b_prefix: &str,
) -> PyResult<PyElementField> {
    let ef = crate::ops::element_field::tensor_ddot(&a.inner, &b.inner, a_prefix, b_prefix)?;
    Ok(PyElementField { inner: ef })
}

/// Elastic stress `σ = D:ε` of `strain`, for each continuum sub-model of `model`.
///
/// `D` is the operator each law predicts with, not the response of the law
/// itself: the Hooke matrix of an elasticity, in its symmetry; the isotropic `D`
/// behind a plasticity's elastic predictor; the **undamaged** `D` a damage law
/// degrades. It turns an imposed strain increment (thermal, given) into the
/// stress it would cause if nothing yielded.
///
/// # Parameters
///
/// - `model`: the sub-models whose elastic operator to apply.
/// - `strain`: the strain at the Gauss points, in tensor convention — the layout
///   of `pyrucast.element_field.deformation` and
///   `pyrucast.element_field.thermal_strain`; in 2-D `eps_zz` with the
///   in-plane ones.
/// - `materials`: the material field; only each law's elastic constants are read
///   (`E`, `nu` when isotropic).
///
/// # Returns
///
/// An `ElementField` with one zone per continuum sub-model, its components the
/// stresses the law writes — in 2-D `sigma_xx`, `sigma_yy`, `sigma_zz`,
/// `sigma_xy`, `sigma_zz` zero in plane stress whatever `eps_zz` says. A
/// sub-model with no elastic operator (conduction, bar, beam, constraint)
/// contributes none.
///
/// # Raises
///
/// `RuntimeError` if `materials` lacks an elastic constant of a law or carries
/// orthotropic constants or axes the law refuses, or if `strain` lacks a
/// component a law reads.
#[py_op(method_on = PyModel)]
#[cfg_attr(feature = "stub-gen", pyo3_stub_gen::derive::gen_stub_pyfunction)]
#[pyfunction]
pub fn elastic_stress(
    model: PyRef<PyModel>,
    strain: PyRef<PyElementField>,
    materials: PyRef<PyElementField>,
) -> PyResult<PyElementField> {
    let ef =
        crate::ops::element_field::elastic_stress(&model.inner, &strain.inner, &materials.inner)?;
    Ok(PyElementField { inner: ef })
}

/// Elastic strain `ε = D⁻¹:σ` of `stress`, for each continuum sub-model of `model`.
///
/// The inverse of `pyrucast.element_field.elastic_stress`: it brings a stress
/// back to the elastic strain that carries it, for instance under other moduli
/// when the material varies with the temperature.
///
/// # Parameters
///
/// - `model`: the sub-models whose elastic operator to invert.
/// - `stress`: the stresses each law writes (`sigma_xx`, …); the state returned
///   by `pyrucast.element_field.integrate_behavior` will do.
/// - `materials`: the material field; only each law's elastic constants are read.
///
/// # Returns
///
/// An `ElementField` in tensor convention, the layout of
/// `pyrucast.element_field.deformation`, so it subtracts from a strain component
/// for component. In plane stress `eps_zz` is the out-of-plane strain the
/// stress causes, `−ν(σ_xx + σ_yy)/E` when isotropic: `σ_zz = 0` is inverted
/// with the material's full compliance.
///
/// # Raises
///
/// `RuntimeError` if `D` is singular at a point (a zero modulus), if
/// `materials` lacks an elastic constant of a law or carries orthotropic
/// constants or axes the law refuses, or if `stress` lacks a component a law
/// reads.
#[py_op(method_on = PyModel)]
#[cfg_attr(feature = "stub-gen", pyo3_stub_gen::derive::gen_stub_pyfunction)]
#[pyfunction]
pub fn elastic_strain(
    model: PyRef<PyModel>,
    stress: PyRef<PyElementField>,
    materials: PyRef<PyElementField>,
) -> PyResult<PyElementField> {
    let ef =
        crate::ops::element_field::elastic_strain(&model.inner, &stress.inner, &materials.inner)?;
    Ok(PyElementField { inner: ef })
}

/// Equivalent stress of `stress`: von Mises, or Hill's form with `coefficients`.
///
/// `σ_eq² = F(σyy − σzz)² + G(σzz − σxx)² + H(σxx − σyy)² + 2Lσyz² + 2Mσxz² + 2Nσxy²`
///
/// The model says which zones carry a continuum stress; their dimension says
/// which components to read:
///
/// | dimension | components read | taken as zero |
/// |---|---|---|
/// | 3-D | the six `sigma_*` | — |
/// | 2-D (every kinematics) | `sigma_xx`, `sigma_yy`, `sigma_zz`, `sigma_xy` | `yz`, `xz` |
///
/// In 2-D `sigma_zz` is the out-of-plane stress — zero in plane stress — or the
/// hoop on a body of revolution.
///
/// # Parameters
///
/// - `model`: the continuum sub-models whose stress to read.
/// - `stress`: the stresses the laws write (`sigma_xx`, …); the output of
///   `pyrucast.element_field.elastic_stress` or the state of
///   `pyrucast.element_field.integrate_behavior` will do, whatever else they
///   carry.
/// - `coefficients`: `[F, G, H, L, M, N]`; the default
///   `[0.5, 0.5, 0.5, 1.5, 1.5, 1.5]` is von Mises, `√(3 J₂)`.
///
/// # Returns
///
/// An `ElementField` with one zone per continuum sub-model, on its Gauss points,
/// and the single component `"von_mises"`.
///
/// # Raises
///
/// `RuntimeError` for coefficients that let the form go negative (each of `L`,
/// `M`, `N`, `F + G`, `G + H`, `H + F`, `FG + GH + HF` must be `≥ 0`), and for a
/// stress missing a component its dimension reads.
#[py_op(method_on = PyModel)]
#[cfg_attr(feature = "stub-gen", pyo3_stub_gen::derive::gen_stub_pyfunction)]
#[pyfunction]
#[pyo3(signature = (model, stress, coefficients=crate::ops::element_field::VON_MISES))]
pub fn von_mises(
    model: PyRef<PyModel>,
    stress: PyRef<PyElementField>,
    coefficients: [f64; 6],
) -> PyResult<PyElementField> {
    let ef = crate::ops::element_field::von_mises(&model.inner, &stress.inner, &coefficients)?;
    Ok(PyElementField { inner: ef })
}

/// Principal stresses of `stress`: the three eigenvalues of its stress matrix.
///
/// The model says which zones carry a continuum stress; their dimension says
/// which components to read:
///
/// | dimension | components read | taken as zero |
/// |---|---|---|
/// | 3-D | the six `sigma_*` | — |
/// | 2-D (every kinematics) | `sigma_xx`, `sigma_yy`, `sigma_zz`, `sigma_xy` | `yz`, `xz` |
///
/// In 2-D the out-of-plane stress `sigma_zz` is sorted together with the two
/// in-plane values, so `sigma_1` is always the largest.
///
/// # Parameters
///
/// - `model`: the continuum sub-models whose stress to read.
/// - `stress`: the stresses the laws write (`sigma_xx`, …); the output of
///   `pyrucast.element_field.elastic_stress` or the state of
///   `pyrucast.element_field.integrate_behavior` will do, whatever else they
///   carry.
///
/// # Returns
///
/// An `ElementField` with one zone per continuum sub-model, on its Gauss points,
/// and the three components `"sigma_1"`, `"sigma_2"`, `"sigma_3"`, from the
/// largest to the smallest.
///
/// # Raises
///
/// `RuntimeError` for a stress missing a component its dimension reads.
#[py_op(method_on = PyModel)]
#[cfg_attr(feature = "stub-gen", pyo3_stub_gen::derive::gen_stub_pyfunction)]
#[pyfunction]
pub fn principal_stress(
    model: PyRef<PyModel>,
    stress: PyRef<PyElementField>,
) -> PyResult<PyElementField> {
    let ef = crate::ops::element_field::principal_stress(&model.inner, &stress.inner)?;
    Ok(PyElementField { inner: ef })
}

/// The input of every law of `model`, computed from the nodal `solution`.
///
/// The model's `B`, of which `pyrucast.node_field.internal_forces` is the
/// transpose. Each law declares which producer feeds it, applied to its own
/// unknowns on its own space:
///
/// | sub-model | producer | zone returned |
/// |---|---|---|
/// | elasticity, plasticity, damage, bar | `pyrucast.element_field.deformation` | `eps_*`, or the measure of the law (`E_*`, `H_*`) |
/// | conduction, Fick | `pyrucast.element_field.gradient` | `grad_T_*`, `grad_c_<species>_*` |
/// | radiation | `pyrucast.element_field.interp_to_gauss` | `T` at the points |
/// | Bernoulli and Timoshenko beams | `pyrucast.element_field.beam_deformation` | `eps`, `kappa*`, `gamma*`, `torsion` |
/// | shell | `pyrucast.element_field.shell_deformation` | `eps_*`, `kappa_*`, `drill`, `gamma_*` |
///
/// # Parameters
///
/// - `model`: the laws whose input to compute.
/// - `solution`: the current solution. Each law reads its own unknowns by name,
///   so one solution — displacement, temperature, multipliers — serves the whole
///   model; an unknown it lacks reads zero.
/// - `materials`: the material field, read by the beams alone (their
///   `Φ = 12EI/(G·A_s·L²)`).
///
/// # Returns
///
/// An `ElementField` with one zone per sub-model carrying a law, on its behaviour
/// space; sub-models without a law (constraints, loads, exchanges) produce
/// nothing. It feeds `pyrucast.element_field.integrate_behavior` as it is.
///
/// # Raises
///
/// `RuntimeError` on a degenerate cell, for any law that differentiates the
/// solution, if a beam's shear stiffness `G·A_s` is not positive, if
/// `materials` lacks a component a beam reads, or if `solution` stands on
/// another `Coords` than `model` — a node number only means something inside
/// one `Coords`.
#[py_op(method_on = PyModel)]
#[cfg_attr(feature = "stub-gen", pyo3_stub_gen::derive::gen_stub_pyfunction)]
#[pyfunction]
pub fn strain(
    model: PyRef<PyModel>,
    solution: PyRef<PyNodeField>,
    materials: PyRef<PyElementField>,
) -> PyResult<PyElementField> {
    let ef = crate::ops::element_field::strain(&model.inner, &solution.inner, &materials.inner)?;
    Ok(PyElementField { inner: ef })
}

/// Integrate every component of `field` over each cell.
///
/// `v_e = Σ_g f(g)·|J|·w_g`, with the field's own quadrature, the `2πr`
/// included on a body of revolution. Integrating `1` gives the measure of every
/// cell; `pyrucast.node_field.to_nodes(…, "sum")` then gathers it at the nodes.
///
/// # Parameters
///
/// - `field`: the field to integrate, at the Gauss points.
/// - `target`: a space of the same mesh with **one point per cell** —
///   `FiniteElementSpace(mesh, quadrature="REDUCED")`, a single point at each
///   centroid.
///
/// # Returns
///
/// An `ElementField` on `target`, with the components of `field`.
///
/// # Raises
///
/// `RuntimeError` if `target` has several points per cell or does not cover the
/// mesh of `field`.
#[py_op(method_on = PyElementField)]
#[cfg_attr(feature = "stub-gen", pyo3_stub_gen::derive::gen_stub_pyfunction)]
#[pyfunction]
pub fn cell_integral(
    field: PyRef<PyElementField>,
    target: PyRef<PyFiniteElementSpace>,
) -> PyResult<PyElementField> {
    let ef = crate::ops::element_field::cell_integral(&field.inner, &target.inner)?;
    Ok(PyElementField { inner: ef })
}

/// Generalized section strains of a beam at the Gauss points of `fespace`.
///
/// The product `B·u` with the element's own `B`, for Bernoulli and Timoshenko
/// beams alike. The configuration is read on the dimension of the `Coords`:
///
/// | `Coords` | unknowns read | components produced |
/// |---|---|---|
/// | 1-D | `w, theta` | `kappa, gamma` |
/// | 2-D | `u_x, u_y, r_z` | `eps, kappa, gamma` |
/// | 3-D | six | `eps, kappa_y, kappa_z, torsion, gamma_y, gamma_z` |
///
/// For an oriented element, the local axes are built and the nodal triples
/// turned into them before the strains are evaluated. The strains are evaluated
/// at each Gauss point: the curvature varies along an unloaded span (`M' = V`),
/// the shear stays constant. Fed to `pyrucast.element_field.integrate_behavior`,
/// they give the section forces (`N = E·A·eps`, `M = E·I·kappa`,
/// `V = G·A_s·gamma`).
///
/// # Parameters
///
/// - `field`: the displacements and rotations, at the nodes.
/// - `fespace`: the FE space of the beam, on SEG2 cells.
/// - `material`: the material field. It is required: the element's
///   interpolation depends on `Φ = 12EI/(G·A_s·L²)`. A material without shear
///   area — a Bernoulli beam's — means `Φ = 0`, so one operator serves both
///   theories.
///
/// # Returns
///
/// An `ElementField` on `fespace` with the components of the table.
///
/// # Raises
///
/// `RuntimeError` if the cells of `fespace` are not SEG2, if `field` does not
/// carry every unknown of the configuration, if `material` has no zone on
/// `fespace` or its zone lacks `E` or the inertia (`I`, or `I_y` and `I_z` in
/// 3-D), if a cell has zero length, if a shear stiffness `G·A_s` is not
/// positive, or if `field` stands on another `Coords` than `fespace` — a node
/// number only means something inside one `Coords`.
#[cfg_attr(feature = "stub-gen", pyo3_stub_gen::derive::gen_stub_pyfunction)]
#[pyfunction]
pub fn beam_deformation(
    field: PyRef<PyNodeField>,
    fespace: PyRef<PyFiniteElementSpace>,
    material: PyRef<PyElementField>,
) -> PyResult<PyElementField> {
    let ef =
        crate::ops::element_field::beam_deformation(&field.inner, &fespace.inner, &material.inner)?;
    Ok(PyElementField { inner: ef })
}

/// Generalized strains of a shell at the Gauss points of `fespace`.
///
/// Read from the six unknowns `u_x…u_z, r_x…r_z`, all in the **local** frame of
/// the facet. `drill` is the drilling residual `θ_z − ω_z`. The transverse shear
/// is constant per element, sampled at the reduced point where the stiffness
/// integrates it: anywhere else would report a strain the element does not
/// carry. Fed to `pyrucast.element_field.integrate_behavior`, they give the
/// generalized forces (`N = D_m·eps`, `M = D_b·kappa`, `Q = D_s·gamma`, and the
/// drilling moment).
///
/// # Parameters
///
/// - `field`: the displacements and rotations, at the nodes.
/// - `fespace`: the FE space of the shell.
/// - `formulation`: `"thick"` or `"kirchhoff"`, which decides the bending rows
///   and whether a transverse shear is reported:
///
///   | formulation | components produced |
///   |---|---|
///   | `"thick"` | `eps_xx…eps_xy`, `kappa_xx…kappa_xy`, `drill`, `gamma_xz, gamma_yz` |
///   | `"kirchhoff"` | the same, without the two shear strains |
///
/// # Returns
///
/// An `ElementField` on `fespace` with the components of the table.
///
/// # Raises
///
/// - `ValueError` for an unknown `formulation`.
/// - `RuntimeError` if `field` does not carry the six shell DOFs, on a
///   `HERMITE3` or `MODEL_EMBEDDED` subspace, if a subspace of `fespace` is
///   not a TRI3 or QUA4 surface in a 3-D configuration, if a cell is
///   degenerate, or if `field` stands on another `Coords` than `fespace` — a
///   node number only means something inside one `Coords`.
#[cfg_attr(feature = "stub-gen", pyo3_stub_gen::derive::gen_stub_pyfunction)]
#[pyfunction]
pub fn shell_deformation(
    field: PyRef<PyNodeField>,
    fespace: PyRef<PyFiniteElementSpace>,
    formulation: crate::models::shell::ShellFormulation,
) -> PyResult<PyElementField> {
    let ef =
        crate::ops::element_field::shell_deformation(&field.inner, &fespace.inner, formulation)?;
    Ok(PyElementField { inner: ef })
}

/// Build a uniform material field for one sub-model.
///
/// A fresh zone on the FE subspace of the sub-model, filled with the given
/// values the physics reads; the others are ignored. A component the physics
/// requires may be left out — a material law may give it: the operator that
/// reads it names it if it is still missing.
///
/// # Parameters
///
/// - `sub_model`: the sub-model whose material to build.
/// - `components_and_values`: the `(component, value)` pairs, one uniform value
///   per component, for instance `[("E", 210e9), ("nu", 0.3)]`.
///
/// # Returns
///
/// A `SubElementField` on the FE subspace of `sub_model`.
///
/// # Raises
///
/// `RuntimeError` for a physics that needs no material (a constraint), or that
/// reads none of the given components.
#[py_op(method_on = PySubModel, name = "material_field")]
#[cfg_attr(feature = "stub-gen", pyo3_stub_gen::derive::gen_stub_pyfunction)]
#[pyfunction]
pub fn sub_material_field(
    sub_model: PyRef<PySubModel>,
    components_and_values: Vec<(String, f64)>,
) -> PyResult<PySubElementField> {
    let pairs: Vec<(&str, f64)> = components_and_values
        .iter()
        .map(|(c, v)| (c.as_str(), *v))
        .collect();
    let sub = crate::ops::element_field::sub_material_field(&sub_model.handle.read(), &pairs)?;
    Ok(PySubElementField {
        handle: Handle::new(sub),
    })
}

/// Build a uniform material field for every sub-model of `model` that needs one.
///
/// The same pairs are applied to every sub-model that consumes material; the
/// others (constraints), and those that read none of the pairs, are skipped. A
/// pair no physics reads is ignored, and a component a physics requires may be
/// left out — a material law may give it: the operator that reads it names it if
/// it is still missing. The field is then given as it is to
/// `pyrucast.matrix.stiffness` and `pyrucast.element_field.integrate_behavior`,
/// which pick for each sub-model the zone on its FE subspace. Once built, it is
/// an ordinary `ElementField`, which can vary in space or be scaled.
///
/// # Parameters
///
/// - `model`: the sub-models whose material to build.
/// - `components_and_values`: the `(component, value)` pairs, one uniform value
///   per component, for instance `[("E", 210e9), ("nu", 0.3)]`.
///
/// # Returns
///
/// An `ElementField` with one zone per sub-model that reads some of the pairs.
#[py_op(method_on = PyModel)]
#[cfg_attr(feature = "stub-gen", pyo3_stub_gen::derive::gen_stub_pyfunction)]
#[pyfunction]
pub fn material_field(
    model: PyRef<PyModel>,
    components_and_values: Vec<(String, f64)>,
) -> PyResult<PyElementField> {
    let pairs: Vec<(&str, f64)> = components_and_values
        .iter()
        .map(|(c, v)| (c.as_str(), *v))
        .collect();
    let ef = crate::ops::element_field::material_field(&model.inner, &pairs)?;
    Ok(PyElementField { inner: ef })
}

/// Build a material field with its own uniform values for each sub-model.
///
/// Different materials zone by zone: the n-th list of pairs goes to the n-th
/// sub-model of `model`.
///
/// # Parameters
///
/// - `model`: the sub-models whose material to build.
/// - `components_and_values_per_sub_model`: one list of `(component, value)`
///   pairs per sub-model of `model`, in order; an empty list skips that
///   sub-model (a constraint), as does a list it reads none of.
///
/// # Returns
///
/// An `ElementField` with one zone per list its sub-model reads some of.
///
/// # Raises
///
/// `RuntimeError` if the number of lists is not the number of sub-models, if
/// a sub-model that needs no material (a constraint) gets a non-empty list,
/// or if two sub-models on the same FE subspace get different values for one
/// component.
#[py_op(method_on = PyModel)]
#[cfg_attr(feature = "stub-gen", pyo3_stub_gen::derive::gen_stub_pyfunction)]
#[pyfunction]
pub fn material_field_per_sub_model(
    model: PyRef<PyModel>,
    components_and_values_per_sub_model: Vec<Vec<(String, f64)>>,
) -> PyResult<PyElementField> {
    // Materialise each inner Vec<(String, f64)> into a Vec<(&str, f64)>,
    // then collect slices into a Vec<&[(&str, f64)]>.
    let owned: Vec<Vec<(&str, f64)>> = components_and_values_per_sub_model
        .iter()
        .map(|v| v.iter().map(|(c, x)| (c.as_str(), *x)).collect())
        .collect();
    let slices: Vec<&[(&str, f64)]> = owned.iter().map(|v| v.as_slice()).collect();
    let ef = crate::ops::element_field::material_field_per_sub_model(&model.inner, &slices)?;
    Ok(PyElementField { inner: ef })
}

/// Integrate the constitutive laws of `model` over a step from A to B.
///
/// Each law takes the converged state at the start of the step, A, and the
/// strain at its end, B, and returns the state at B, point by point. For a
/// linear law the result is consistent with the assembled stiffness
/// (`∫ Bᵀ·flux = K·u`); a non-linear law gives its exact response. Constraint
/// sub-models, which have no law, are skipped; the zones of `start`, `end`
/// and `materials` are paired by FE subspace.
///
/// # Parameters
///
/// - `model`: the laws to integrate.
/// - `start`: the state at A, the output of the previous step (stress, internal
///   variables, strain at A); on a first step,
///   `pyrucast.element_field.initial_state(model, materials)`.
/// - `end`: the input of the laws at the end of the step, `ε(B)` —
///   from `pyrucast.element_field.strain`, or a producer such as
///   `pyrucast.element_field.deformation` or `pyrucast.element_field.gradient`.
/// - `materials`: the material field, zone by zone.
/// - `dt`: the time increment; `None` when no law depends on the rate.
///
/// # Returns
///
/// The material state at B of every sub-model carrying a law: the dual flux or
/// stress and the updated internal variables — to give back as `start` at the
/// next step.
///
/// # Raises
///
/// `RuntimeError` if a rate-dependent law (creep, viscoplasticity) gets no
/// `dt`, if `start` lacks a component a law reads back, if `end` lacks a
/// component the law reads, if `materials` lacks a component a law requires,
/// if it carries a value a law refuses (a non-positive modulus, a null
/// orthotropy axis, a Poisson ratio that makes the compliance singular, a
/// shell fibre normal to its facet), or if the local integration of a law
/// fails — a strain increment too large.
#[py_op(method_on = PyModel)]
#[cfg_attr(feature = "stub-gen", pyo3_stub_gen::derive::gen_stub_pyfunction)]
#[pyfunction]
#[pyo3(signature = (model, start, end, materials, dt=None))]
pub fn integrate_behavior(
    model: PyRef<PyModel>,
    start: PyRef<PyElementField>,
    end: PyRef<PyElementField>,
    materials: PyRef<PyElementField>,
    dt: Option<f64>,
) -> PyResult<PyElementField> {
    let ef = crate::ops::element_field::behavior::integrate(
        &model.inner,
        &start.inner,
        &end.inner,
        &materials.inner,
        dt,
    )?;
    Ok(PyElementField { inner: ef })
}

/// The rest state of `model`, the `start` of a first step.
///
/// What each law carries before anything happened, to give as `start` to
/// `pyrucast.element_field.integrate_behavior` and `pyrucast.matrix.tangent`.
/// Nearly every law rests at zero; a law whose internal variable starts from a
/// material constant seeds it from `materials` (Gurson's porosity from `f_0`).
///
/// # Parameters
///
/// - `model`: the laws whose rest state to build.
/// - `materials`: the material field, read by the laws that seed a variable.
///
/// # Returns
///
/// An `ElementField` with one zone per sub-model carrying a law, on its
/// behaviour subspace, with every component that law writes. Constraint
/// sub-models, which have no law, are skipped.
///
/// # Raises
///
/// `RuntimeError` if `materials` does not carry every component of a law's
/// contract.
#[py_op(method_on = PyModel)]
#[cfg_attr(feature = "stub-gen", pyo3_stub_gen::derive::gen_stub_pyfunction)]
#[pyfunction]
pub fn initial_state(
    model: PyRef<PyModel>,
    materials: PyRef<PyElementField>,
) -> PyResult<PyElementField> {
    let ef = crate::ops::element_field::behavior::initial_state(&model.inner, &materials.inner)?;
    Ok(PyElementField { inner: ef })
}

/// A 0/1 mask of `field` against a band of values, component by component.
///
/// The result has the structure of the input — same zones, same support, same
/// components, same Gauss points —, only the values are rewritten: `1.0` inside
/// the band, `0.0` outside. It therefore multiplies term by term with the input.
/// There is **no** AND across components: each value stands on its own. The
/// comparisons `>=`, `>`, `<=`, `<` of a field against a number build the same
/// mask. Its sibling `pyrucast.mesh.select` extracts the passing cells instead,
/// as a `Mesh`.
///
/// # Parameters
///
/// - `field`: an `ElementField` or a `SubElementField`.
/// - `ge`, `gt`: the lower bound, `v ≥ ge` or `v > gt` — at most one of the two.
/// - `le`, `lt`: the upper bound, `v ≤ le` or `v < lt` — at most one of the two.
///   A bound left out leaves that side open; at least one bound is given.
/// - `components`: the components to test, the others left at `1.0` (neutral
///   for the product); a zone missing a listed component is left all `1.0`.
///   `None` tests every component.
///
/// # Returns
///
/// A field of the type of `field`, with the same structure.
///
/// # Raises
///
/// - `TypeError` if `field` is neither an `ElementField` nor a `SubElementField`.
/// - `RuntimeError` if no bound is given, if both bounds of one side are, or if
///   the lower bound exceeds the upper one.
#[cfg_attr(feature = "stub-gen", pyo3_stub_gen::derive::gen_stub_pyfunction)]
#[pyfunction]
#[pyo3(name = "mask_element")]
#[pyo3(signature = (field, ge=None, gt=None, le=None, lt=None, components=None))]
#[allow(clippy::too_many_arguments)]
pub fn mask(
    py: Python<'_>,
    field: &Bound<'_, PyAny>,
    ge: Option<f64>,
    gt: Option<f64>,
    le: Option<f64>,
    lt: Option<f64>,
    components: Option<Vec<String>>,
) -> PyResult<Py<PyAny>> {
    if let Ok(f) = field.extract::<PyRef<PyElementField>>() {
        Ok(Py::new(py, mask_element_field(f, ge, gt, le, lt, components)?)?.into_any())
    } else if let Ok(f) = field.extract::<PyRef<PySubElementField>>() {
        Ok(Py::new(py, mask_sub_element_field(f, ge, gt, le, lt, components)?)?.into_any())
    } else {
        Err(PyTypeError::new_err(
            "expected a PyElementField or PySubElementField",
        ))
    }
}

// The two flavours of `mask`: same setup as in `node_field` — unregistered, they
// serve only to give `#[py_op]` a method at the precise type, with its own
// documentation.

/// Per-component 0/1 **mask** of this field against a value band — same
/// structure as the field: same zones, same support, same components, same
/// Gauss points, only the values are rewritten (`1.0` inside the band, `0.0`
/// outside). The result is therefore multipliable term by term with the field.
///
/// Its sibling `pyrucast.mesh.select` extracts the passing *cells* instead, and
/// produces a `Mesh`.
///
/// The band is set by the four comparison bounds `ge` (`≥`), `gt` (`>`),
/// `le` (`≤`), `lt` (`<`). There is **no** AND across components: each value
/// stands on its own. `components=None` tests every component; a `components`
/// list tests only those, leaving the others at `1.0` (identity for the
/// product), and a zone missing a listed component is left all-`1.0`.
#[py_op(method_on = PyElementField, name = "mask")]
#[pyfunction]
#[pyo3(signature = (field, ge=None, gt=None, le=None, lt=None, components=None))]
pub fn mask_element_field(
    field: PyRef<PyElementField>,
    ge: Option<f64>,
    gt: Option<f64>,
    le: Option<f64>,
    lt: Option<f64>,
    components: Option<Vec<String>>,
) -> PyResult<PyElementField> {
    let band = crate::atoms::Band::new(ge, gt, le, lt)?;
    Ok(PyElementField {
        inner: crate::ops::element_field::mask(&field.inner, &band, components)?,
    })
}

/// Per-component 0/1 **mask** of this sub-field against a value band — same
/// structure as the sub-field: same support, same components, same Gauss
/// points, only the values are rewritten (`1.0` inside the band, `0.0`
/// outside). The result is therefore multipliable term by term with the
/// sub-field.
///
/// Its sibling `pyrucast.mesh.select` extracts the passing *cells* instead, and
/// produces a `Mesh`.
///
/// The band is set by the four comparison bounds `ge` (`≥`), `gt` (`>`),
/// `le` (`≤`), `lt` (`<`). There is **no** AND across components: each value
/// stands on its own. `components=None` tests every component; a `components`
/// list tests only those, leaving the others at `1.0` (identity for the
/// product). A listed component the sub-field does not carry leaves it
/// all-`1.0`.
#[py_op(method_on = PySubElementField, name = "mask")]
#[pyfunction]
#[pyo3(signature = (field, ge=None, gt=None, le=None, lt=None, components=None))]
pub fn mask_sub_element_field(
    field: PyRef<PySubElementField>,
    ge: Option<f64>,
    gt: Option<f64>,
    le: Option<f64>,
    lt: Option<f64>,
    components: Option<Vec<String>>,
) -> PyResult<PySubElementField> {
    let band = crate::atoms::Band::new(ge, gt, le, lt)?;
    let out = crate::ops::element_field::mask_sub(&field.handle.read(), &band, components);
    Ok(PySubElementField {
        handle: Handle::new(out),
    })
}
