//! Python wrapper for the solver operation in [`crate::ops::solver`].
//!
//! Free functions solving a linear system into a [`PyNodeField`] and finding
//! eigenmodes, each mode a `dict`. Kept here — mirroring `src/ops/solver/` —
//! per the `py/ops/` convention (their identity is the *operation*, not their
//! result).

use crate::containers::matrix::Matrix;
use crate::ops::solver::{
    ActiveSetMethod, Mode, Normalization, RelationMethod, SolveMethod, SolveOptions, Verbosity,
};
use crate::py::matrix::PyMatrix;
use crate::py::mesh::PyMesh;
use crate::py::node::PyNode;
use crate::py::node_field::PyNodeField;
use crate::py::signals::PySignals;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use pyrucast_macros::py_op;

/// Solve the linear system `A·x = b` for `x` (sparse direct, faer).
///
/// The matrix carries everything the solve needs: its relation rows, their
/// coefficients and their sense (`=`, `>=`, `<=`), declared by the constraints
/// that built them — no model is passed alongside. As soon as it carries an
/// inequality, an active-set loop decides which relations are saturated: an
/// active relation holds as an equation (its `lambda` is `<= 0` for `>=`, `>= 0`
/// for `<=`), an inactive one reports `lambda = 0`.
///
/// # Parameters
///
/// - `matrix`: the assembled system `A`.
/// - `rhs`: the right-hand side `b`, read at every row of `matrix`; a row no zone
///   of `rhs` defines reads zero. The imposed value of a constraint relation
///   lives at its multiplier node, component `imposed`.
/// - `method`: the factorization. `"lu"` works on any square matrix; `"ldlt"`
///   asks that the system be symmetric, with multipliers or not, and stores one
///   triangle of factors where the LU stores two; `"ldmt"` asks only that the
///   non-zeros of the system sit symmetrically, as those of a matrix assembled
///   from a model do, and stores two triangles of a size similar to those of the
///   LU, for a lower peak of memory; `"cholesky"` asks that the system be
///   symmetric **and** positive definite — never a system with multipliers,
///   usually one reduced by elimination. The active-set loop factorizes the
///   same way. With `"cholesky"`, it needs `active_set="schur"`, a structure
///   that holds with every inequality released and, if `matrix` carries
///   equalities, `relations="eliminate"`.
/// - `relations`: how the constraint relations are enforced. `"lagrange"`: by
///   their multipliers, the system solved as assembled. `"eliminate"`: each
///   equality relation eliminates one unknown and the smaller system left,
///   without multipliers, is solved; an inequality is not eliminated, it stays
///   on the reduced system and is resolved by the same active-set loop. Scope of
///   `"eliminate"`: each relation eliminates an unknown of its own, which
///   appears in no other equality relation.
/// - `active_set`: how each status of the active-set loop is factorized, read
///   only when `matrix` carries an inequality. `"schur"` factorizes the
///   inequality-free base once and updates it per status, falling back on
///   `"refactorize"` when that base is singular; `"refactorize"` factorizes the
///   full system at each status change.
/// - `cache`: reuse what a previous solve stored on `matrix` — the
///   factorization, the condensation, the active-set state and its last status —
///   and store what this one computes. The store is cleared when the matrix
///   changes. A matrix keeps one of them at a time, and a factorization serves
///   the `method` it was made with only: another `relations` or `method`
///   computes afresh and replaces it. So does asking for `check_singular` after
///   a solve without it, unless `matrix` carries an inequality: what is stored
///   is then kept, and only the final status is checked. `False` neither reads
///   nor fills it.
/// - `max_iter`: the bound of the active-set loop, in status changes.
/// - `tol`: the sign tolerance of the active-set loop, on the multiplier and on
///   the gap. It has no unit: before the loop, `solve` scales the system so that
///   its unknowns, its multipliers and its gaps are comparable, and `tol` is a
///   fraction of the largest unknown or multiplier. A wide open gap does not enlarge
///   it. Rounding stays far below the default.
/// - `verbosity`: how much the solve reports on stdout: `"silent"`, `"brief"` or
///   `"detailed"`.
/// - `check_singular`: refuse a matrix that is singular to rounding, the
///   stiffness of a part nothing holds. The error names an unknown left free,
///   except when a pivot is exactly zero: nothing then tells it from its
///   neighbours. The check takes a few solves after each factorization, and none when a
///   factorization already checked is reused. With an inequality, it applies to
///   the status the active-set loop ends on. `"schur"` factorizes that status
///   for it, by `"ldlt"` if `method` is `"cholesky"`, unless the previous solve
///   ended on the same one, already checked.
///
/// # Returns
///
/// The solution, read at the columns of `matrix`: one zone per column support of
/// its blocks, each on the support of the block itself. Two solves of the same
/// model therefore share their supports, and their fields combine zone by zone.
/// The multiplier of every relation comes back at its node, component `lambda`,
/// whether the relations were kept or eliminated.
///
/// # Raises
///
/// `RuntimeError` if `matrix` and `rhs` stand on different `Coords`, if `matrix`
/// has no assembled values or is not square, if a method other than `"cholesky"`
/// meets an exactly zero pivot (an unknown nothing holds at all), if
/// `check_singular` finds the matrix singular to rounding, if `"ldlt"` or
/// `"ldmt"` misses the known solution it is checked on, if `"ldlt"` or
/// `"cholesky"` meets a matrix not declared symmetric, if `"ldmt"` meets a matrix
/// whose non-zeros do not sit symmetrically, if `"cholesky"` meets a matrix that
/// is not positive definite, if there is not enough memory for the factors, if a
/// relation is out of the scope of `"eliminate"`, or if the active-set loop has
/// not converged after `max_iter` status changes. `ValueError` for an unknown
/// `method`, `relations`, `active_set` or `verbosity`. `KeyboardInterrupt` on
/// `Ctrl+C`.
///
/// # Notes
///
/// `Ctrl+C` is honoured between the phases of the solve and at each status
/// change; a factorization is a single library call and is not interrupted
/// mid-way.
///
/// Without `check_singular`, a matrix that is singular only up to rounding is
/// not always reported: a structure left free to move as a rigid body, its
/// boundary conditions forgotten, can come back as a finite but absurdly large
/// solution. Ask for the check when the magnitudes are implausible.
///
/// `check_singular` estimates the reciprocal condition number of the matrix
/// brought to a unit diagonal, and refuses it when that number is
/// below the machine precision, 2.2e-16. It therefore also refuses a structure
/// that is held but so slender, or has stiffnesses so different, that rounding
/// swamps the solution.
#[py_op(method_on = PyMatrix)]
#[cfg_attr(feature = "stub-gen", pyo3_stub_gen::derive::gen_stub_pyfunction)]
#[pyfunction]
#[pyo3(signature = (
    matrix,
    rhs,
    method = SolveMethod::Lu,
    relations = RelationMethod::Lagrange,
    active_set = ActiveSetMethod::SchurComplement,
    cache = true,
    max_iter = 100,
    tol = 1e-10,
    verbosity = Verbosity::Silent,
    check_singular = false,
))]
#[allow(clippy::too_many_arguments)]
pub fn solve(
    py: Python<'_>,
    matrix: PyRef<PyMatrix>,
    rhs: PyRef<PyNodeField>,
    method: SolveMethod,
    relations: RelationMethod,
    active_set: ActiveSetMethod,
    cache: bool,
    max_iter: usize,
    tol: f64,
    verbosity: Verbosity,
    check_singular: bool,
) -> PyResult<PyNodeField> {
    let options = SolveOptions {
        method,
        relations,
        active_set,
        cache,
        max_iter,
        tol,
        check_singular,
        verbosity,
    };
    let solution = crate::ops::solver::solve_cancellable_with_options(
        &matrix.inner,
        &rhs.inner,
        &options,
        &PySignals(py),
    )?;
    Ok(PyNodeField { inner: solution })
}

/// The `count` eigenvalues of `a x = λ b x` nearest `shift`, and their modes.
///
/// Vibrations take the stiffness and the mass (`λ = ω²`), buckling the
/// stiffness and the geometric stiffness. The relations `a` carries (the
/// multipliers of `dirichlet`, `mpc`…) hold in every mode.
///
/// The modes are those of the shift-inverted operator `(a − shift·b)⁻¹ b`:
/// `a − shift·b` is factorized once, as `solve` does, and a Krylov-Schur
/// iteration runs over the unknowns `b` carries, as `y_i = x_i·√|c_ii|`
/// (`c = a − shift·b`) so that unknowns of very different sizes weigh alike —
/// the pressure and the potential of `pyrucast.model.acoustic_fluid`, some
/// 1e6–1e7 apart in SI units. Each mode is then completed (unknowns without
/// mass, multipliers) and checked by its backward error in these scaled
/// unknowns, on the primal rows; modes of a common eigenvalue come out
/// `b`-orthogonal.
///
/// On a row where `a` holds nothing, every mode of nonzero `λ` has
/// `(b x)_i = 0`, so the operator drops that row of `b v`: no such mode
/// changes, and the modes that `b` would put at `λ = 0` — one per such row,
/// the potential `phi` of `pyrucast.model.acoustic_fluid` — are never retained.
/// A part whose stiffness is left out of `a` therefore stays still in every
/// mode, rather than showing up as modes at `λ = 0`.
///
/// # Parameters
///
/// - `a`, `b`: assembled symmetric matrices; on the modes found, `a` or `b` is
///   positive definite (the stiffness, or the mass).
/// - `count`: how many modes; at most the number of rows of `b` on which `a`
///   holds a value.
/// - `shift`: the value near which to look, in the units of `λ` (`ω²` for
///   vibrations). A free structure has `λ = 0`: give it a negative shift.
/// - `normalization`: `"mass"` scales each shape to `φᵀbφ = ±1`, so that, projected
///   on the modes, `b` becomes the identity and `a` the diagonal of the
///   eigenvalues; `"max"` scales its value of largest magnitude to `1`. Either way,
///   that value is positive — the first one, when several are equal to within
///   `1e-9` (the symmetric points of a symmetric structure).
///
/// # Returns
///
/// The modes, in increasing order of `λ`. A mode is a `dict`:
///
/// - `"node"`: its own `Node`, at the origin of the matrices' `Coords`: it carries
///   the mode's coordinate `alpha` and its force `f_alpha` in what is projected
///   on the modes.
/// - `"support"`: the POI1 `Mesh` shared by the modes of the list, whose nodes are
///   exactly theirs. A slice or a union of lists needs its own:
///   `s = pyrucast.mesh.poi1_from_nodes([m["node"] for m in part])`, then
///   `[{**m, "support": s} for m in part]`.
/// - `"eigenvalue"`: `λ`.
/// - `"shape"`: the shape, a `NodeField` on the column supports of `a` (those
///   `solve` returns), without the multipliers.
/// - `"pairs"`: the `(primal, dual)` names of the shape, as `xty` takes them.
/// - `"generalized_mass"`: `φᵀbφ` of the scaled shape.
///
/// # Raises
///
/// `RuntimeError` if `a` and `b` stand on different `Coords`, if one has no
/// assembled values or is not symmetric, if `a` carries a unilateral relation, if
/// `a − shift·b` is singular, if a mode does not converge, or if the modes found
/// are not independent ("neither a nor b is positive definite on the modes
/// found"). `ValueError` for an unknown `normalization`. `KeyboardInterrupt` on
/// `Ctrl+C`.
///
/// # Notes
///
/// One known case fails although the modes exist (GitHub issue #31): a double
/// eigenvalue (a beam of square section) may come out of the iteration as a
/// complex pair; its two modes then get the same vector, and the call fails.
///
/// `Ctrl+C` is honoured between the steps: after the factorization of
/// `a − shift·b`, after the Krylov-Schur iteration and before the solve of each
/// mode. The factorization and the iteration are single library calls and are
/// not interrupted mid-way.
#[cfg_attr(feature = "stub-gen", pyo3_stub_gen::derive::gen_stub_pyfunction)]
#[pyfunction]
#[pyo3(signature = (a, b, count, shift = 0.0, normalization = Normalization::Mass))]
pub fn eigen<'py>(
    py: Python<'py>,
    a: PyRef<PyMatrix>,
    b: PyRef<PyMatrix>,
    count: usize,
    shift: f64,
    normalization: Normalization,
) -> PyResult<Vec<Bound<'py, PyDict>>> {
    let (a, b) = (&a.inner, &b.inner);
    let modes =
        crate::ops::solver::eigen_cancellable(a, b, count, shift, normalization, &PySignals(py))?;
    modes
        .into_iter()
        .map(|mode| mode_to_dict(py, mode))
        .collect()
}

/// The complex modes of `[K + iωC − ω²M] X = 0` for small dense problems.
///
/// `q(t) = X·exp(iωt)`: `Re ω` is the damped angular frequency and `Im ω` the
/// decay rate, positive for a damped mode. The problem is written in first order
/// and solved by a dense QZ on `2n × 2n` matrices, `n` the unknowns of the three
/// matrices together. Every finite eigenvalue comes out: an oscillating mode
/// together with its mirror `−ω̄`, of conjugate shape.
///
/// It is meant for matrices projected on real modes (`project_on_basis`): the
/// shapes then hold modal coordinates `alpha`, which `recombine` brings back to
/// the physical unknowns, part by part, with the real modes.
///
/// # Parameters
///
/// - `mass`, `stiffness`: assembled matrices without relations.
/// - `damping`: the damping matrix; `None` for none.
/// - `normalization`: `"mass"` scales each shape to `XᴴMX = 1`, `"max"` its value
///   of largest modulus to `1`. Either way, that value is real and positive — the
///   first one, when several are equal to within `1e-9`, as in `eigen`.
///
/// # Returns
///
/// The modes, sorted by `|ω|`, then by `Re ω`, each a `dict` with the keys of
/// `eigen` (`"node"`, `"support"`, `"eigenvalue"`, `"shape"`, `"pairs"`,
/// `"generalized_mass"`) and two more: `"eigenvalue"` holds `Re ω` and
/// `"eigenvalue_imag"` `Im ω`; `"shape"` holds `Re X` and `"shape_imag"` `Im X`.
/// The generalized mass is `XᴴMX`.
///
/// # Raises
///
/// `RuntimeError` if two matrices stand on different `Coords`, if one carries
/// relations (project it on real modes first) or has no assembled values, if the
/// three together are not square, or if the QZ iteration does not converge.
/// `ValueError` for an unknown `normalization`. `KeyboardInterrupt` on `Ctrl+C`.
///
/// # Notes
///
/// `Ctrl+C` is honoured once the dense matrices are built and after the QZ
/// iteration, which is a single library call and is not interrupted mid-way.
#[cfg_attr(feature = "stub-gen", pyo3_stub_gen::derive::gen_stub_pyfunction)]
#[pyfunction]
#[pyo3(signature = (mass, stiffness, damping = None, normalization = Normalization::Mass))]
pub fn quadratic_eigen<'py>(
    py: Python<'py>,
    mass: PyRef<PyMatrix>,
    stiffness: PyRef<PyMatrix>,
    damping: Option<PyRef<PyMatrix>>,
    normalization: Normalization,
) -> PyResult<Vec<Bound<'py, PyDict>>> {
    let none = Matrix::default();
    let (mass, stiffness) = (&mass.inner, &stiffness.inner);
    let damping = damping.as_ref().map_or(&none, |d| &d.inner);
    let modes = crate::ops::solver::quadratic_eigen_cancellable(
        mass,
        stiffness,
        damping,
        normalization,
        &PySignals(py),
    )?;
    modes
        .into_iter()
        .map(|mode| mode_to_dict(py, mode))
        .collect()
}

/// A mode as Python sees it: a `dict` holding the mode's handles.
pub(crate) fn mode_to_dict(py: Python<'_>, mode: Mode) -> PyResult<Bound<'_, PyDict>> {
    let dict = PyDict::new(py);
    dict.set_item("node", Py::new(py, PyNode::from_node(mode.node))?)?;
    dict.set_item(
        "support",
        Py::new(
            py,
            PyMesh {
                inner: mode.support,
            },
        )?,
    )?;
    dict.set_item("eigenvalue", mode.eigenvalue)?;
    if let Some(value) = mode.eigenvalue_imag {
        dict.set_item("eigenvalue_imag", value)?;
    }
    dict.set_item("shape", Py::new(py, PyNodeField { inner: mode.shape })?)?;
    if let Some(shape) = mode.shape_imag {
        dict.set_item("shape_imag", Py::new(py, PyNodeField { inner: shape })?)?;
    }
    dict.set_item("pairs", mode.pairs)?;
    dict.set_item("generalized_mass", mode.generalized_mass)?;
    Ok(dict)
}

/// The modes of a Python list, each a `dict` with the keys `eigen` returns:
/// `"node"`, `"support"`, `"eigenvalue"`, `"shape"`, `"pairs"`,
/// `"generalized_mass"`, and optionally `"eigenvalue_imag"`, `"shape_imag"`.
/// The handles pass as they are: two calls on the same list see the same
/// support.
pub(crate) fn modes_from_dicts(modes: &[Bound<'_, PyDict>]) -> PyResult<Vec<Mode>> {
    use crate::aggregate::Aggregate;
    use crate::containers::mesh::Mesh;
    use crate::containers::node_field::NodeField;
    use pyo3::exceptions::PyValueError;
    modes
        .iter()
        .enumerate()
        .map(|(rank, dict)| {
            let item = |key: &str| -> PyResult<Bound<'_, PyAny>> {
                dict.get_item(key)?.ok_or_else(|| {
                    PyValueError::new_err(format!("mode {rank}: missing key `{key}`"))
                })
            };
            let field = |value: Bound<'_, PyAny>| -> PyResult<NodeField> {
                Ok(value
                    .extract::<PyRef<PyNodeField>>()?
                    .inner
                    .union(&NodeField::default())?)
            };
            let shape_imag = match dict.get_item("shape_imag")? {
                Some(value) => Some(field(value)?),
                None => None,
            };
            let eigenvalue_imag = match dict.get_item("eigenvalue_imag")? {
                Some(value) => Some(value.extract()?),
                None => None,
            };
            Ok(Mode {
                node: item("node")?.extract::<PyRef<PyNode>>()?.as_node().clone(),
                support: item("support")?
                    .extract::<PyRef<PyMesh>>()?
                    .inner
                    .union(&Mesh::default())?,
                eigenvalue: item("eigenvalue")?.extract()?,
                eigenvalue_imag,
                shape: field(item("shape")?)?,
                shape_imag,
                pairs: item("pairs")?.extract()?,
                generalized_mass: item("generalized_mass")?.extract()?,
            })
        })
        .collect()
}
