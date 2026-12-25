//! The sparse direct path of [`super::solve`]: `A · x = b`, the relations
//! enforced by their multipliers as assembled.
//!
//! This module bridges the abstract [`Matrix`] / [`NodeField`] objects and the
//! sparse linear algebra of [`faer`]. Its [`solve`]:
//!
//! 1. hands faer the assembled CSR **borrowed**: one counting-sort transpose
//!    into column-major arrays, wrapped as a `SparseColMatRef`. The matrix is
//!    never materialised in another form;
//! 2. reads a right-hand-side vector out of the `NodeField`, one entry
//!    per **row DOF** of the matrix (zones resolved first-found; missing
//!    entries default to `0.0`);
//! 3. runs a multithreaded sparse factorization — **LU** with partial pivoting
//!    by default; when the caller asks for it, **`L·D·Lᵀ`** on a symmetric
//!    matrix, **Cholesky** on a symmetric positive definite one, or
//!    **`L·D·Mᵀ`** on one that is symmetric by its non-zeros only;
//! 4. wraps the solution back into a fresh single-zone `NodeField`
//!    indexed by the **column DOFs** of the matrix.
//!
//! The factorization is **reusable**: it is cached inside the `Matrix`
//! ([`SolveOptions::cache`]), so a Newton loop or a multi-load-case run pays
//! for it once and only redoes descent / back-substitution afterwards —
//! *factor once, solve many*. [`SolveMethod`] is the seam that already carries
//! LU, `L·D·Lᵀ`, `L·D·Mᵀ` and Cholesky, and through which an iterative back-end
//! could be selected later without touching the call sites.
//!
//! # Example
//!
//! ```
//! # use pyrucast::models::symmetry::MaterialSymmetry;
//! use pyrucast::containers::field::SubField;
//! use pyrucast::aggregate::Aggregate;
//! use pyrucast::coords::Coords;
//! use pyrucast::containers::element_field::{ElementField, SubElementField};
//! use pyrucast::atoms::ElementType;
//! use pyrucast::containers::finite_element_space::FiniteElementSpace;
//! use pyrucast::containers::mesh::{Mesh, SubMesh};
//! use pyrucast::containers::model::{Model, SubModel};
//! use pyrucast::atoms::Node;
//! use pyrucast::containers::node_field::{NodeField, SubNodeField};
//! use pyrucast::ops::matrix;
//! use pyrucast::ops::solver::solve;
//! use pyrucast::handle::Handle;
//!
//! // 1-D Poisson on [0, 1] with one SEG2 element, k = 1.
//! let coords = Handle::new(Coords::new(1).unwrap());
//! let a = Node::create_in(coords.clone(), &[0.0]).unwrap();
//! let b = Node::create_in(coords.clone(), &[1.0]).unwrap();
//! let mut mesh = Mesh::from_submesh(SubMesh::new(coords.clone(), ElementType::SEG2));
//! mesh.add_cell(&[a.id(), b.id()]).unwrap();
//! let fes = FiniteElementSpace::lagrange1(&mesh).unwrap();
//! let sub = fes.get(0).unwrap();
//! let mut mat = SubElementField::new(sub.clone(), vec!["k".into()]).unwrap();
//! mat.set_uniform("k", 1.0).unwrap();
//! let mut materials = ElementField::empty();
//! materials.add_sub(Handle::new(mat)).unwrap();
//!
//! let mut model = Model::empty();
//! model
//!     .add_sub(Handle::new(SubModel::heat_conduction(sub, MaterialSymmetry::Isotropic).unwrap()))
//!     .unwrap();
//! // Dirichlet at both ends: each constraint mints its multiplier node
//! // beside its imposed node.
//! let imposed_a = Mesh::from_submesh(SubMesh::poi1_from_nodes(std::slice::from_ref(&a)).unwrap());
//! let imposed_b = Mesh::from_submesh(SubMesh::poi1_from_nodes(std::slice::from_ref(&b)).unwrap());
//! let dir_a = SubModel::dirichlet(&imposed_a, &model, "T", Default::default()).unwrap();
//! let dir_b = SubModel::dirichlet(&imposed_b, &model, "T", Default::default()).unwrap();
//! let mult_a = dir_a.multiplier_nodes()[0];
//! let mult_b = dir_b.multiplier_nodes()[0];
//! model.add_sub(Handle::new(dir_a)).unwrap();
//! model.add_sub(Handle::new(dir_b)).unwrap();
//!
//! // Load: imposed values T_a = 0, T_b = 1 at the multiplier nodes (slot "imposed").
//! let mut load_sm = SubMesh::new(coords.clone(), ElementType::POI1);
//! load_sm.add_cell(&[mult_a]).unwrap();
//! load_sm.add_cell(&[mult_b]).unwrap();
//! let load_sm_h = Handle::new(load_sm);
//! let mut rhs = SubNodeField::from_poi1(&load_sm_h, vec!["imposed".into()]).unwrap();
//! rhs.set_value(mult_a, "imposed", 0.0).unwrap();
//! rhs.set_value(mult_b, "imposed", 1.0).unwrap();
//! let rhs = NodeField::from_sub(rhs);
//!
//! let k = pyrucast::ops::matrix::stiffness(&model, &materials).unwrap();
//! let solution = solve(&k, &rhs).unwrap();
//! // Solution: T(a) = 0, T(b) = 1, λ_a = +1, λ_b = -1 (boundary fluxes).
//! assert!((solution.value(a.id(), "T").unwrap() - 0.0).abs() < 1e-12);
//! assert!((solution.value(b.id(), "T").unwrap() - 1.0).abs() < 1e-12);
//! ```

use crate::containers::matrix::{DofKey, Matrix};
use crate::containers::node_field::NodeField;
use crate::error::{PyrucastError, Result};
use crate::interrupt::Cancel;
use crate::models::MULTIPLIER;
use crate::named::Named;

use super::ldlt::SparseLdlt;
use super::ldmt::SparseLdmt;
use super::relations::dofs_named;
use super::scaling::SystemScaling;
use super::singular::Unknowns;
use super::SolveOptions;
use faer::linalg::solvers::SolveCore;
use faer::sparse::linalg::LltError;
use faer::sparse::{SparseColMatRef, SymbolicSparseColMatRef};
use faer::Conj;
use nalgebra_sparse::CsrMatrix;
use std::sync::Arc;

/// A faer sparse LU factorization over `usize` indices and `f64` values — the
/// direct back-end shared by [`Factorization`] (full saddle-point system) and
/// [`crate::ops::solver::eliminate`] (reduced condensed system).
pub(crate) type SparseLu = faer::sparse::linalg::solvers::Lu<usize, f64>;

/// A faer sparse Cholesky (`L·Lᵀ`) factorization, for the matrices that admit
/// one.
pub(crate) type SparseLlt = faer::sparse::linalg::solvers::Llt<usize, f64>;

/// The factorization a matrix turned out to admit.
///
/// `L·Lᵀ` stores **one** triangle of factors where `L·U` stores two, searches no
/// pivot, and is ordered by AMD rather than COLAMD — the ordering suited to a
/// symmetric pattern. It is worth attempting whenever the matrix is symmetric,
/// and it is only an attempt: positive-definiteness is a numerical property that
/// depends on the boundary conditions, so nothing can declare it in advance.
/// An unconstrained stiffness is only *semi*-definite, and a Lagrange
/// saddle-point is symmetric **indefinite** — never positive definite. That one
/// is what `L·D·Lᵀ` is for: one triangle too, and pivots of either sign.
///
/// Every variant answers `solve_in_place` identically.
// faer's `Lu` is an order of magnitude wider than its `Llt` (344 bytes against
// 32), and an enum is as wide as its widest variant. Here that costs nothing: a
// factorization exists once per matrix, cached behind an `Arc`, never copied
// nor stored in numbers — 312 bytes beside factors of megabytes. A box would
// buy nothing back, and cost the reader an indirection to see through.
#[allow(clippy::large_enum_variant)]
enum Factors {
    /// `L·Lᵀ` — the matrix was symmetric positive definite.
    Cholesky(SparseLlt),
    /// `L·D·Lᵀ` — the matrix was symmetric, definite or not.
    Ldlt(SparseLdlt),
    /// `L·D·Mᵀ` — the non-zeros of the matrix sit symmetrically.
    Ldmt(SparseLdmt),
    /// `L·U` with partial pivoting — everything else.
    Lu(SparseLu),
}

impl Factors {
    /// What every factorization answers: to solve with the matrix, and with its
    /// transpose.
    fn core(&self) -> &dyn SolveCore<f64> {
        match self {
            Factors::Cholesky(llt) => llt,
            Factors::Ldlt(ldlt) => ldlt,
            Factors::Ldmt(ldmt) => ldmt,
            Factors::Lu(lu) => lu,
        }
    }
}

/// A factorized matrix, and what it was asked for.
pub(crate) struct Factored {
    factors: Factors,
    /// Whether the matrix was found regular ([`SolveOptions::check_singular`]).
    checked: bool,
}

impl Factored {
    /// Solve `A·x = b` in place against this factorization.
    pub(crate) fn solve_in_place(&self, b: &mut [f64]) {
        let n = b.len();
        let x = faer::MatMut::from_column_major_slice_mut(b, n, 1);
        self.factors.core().solve_in_place_with_conj(Conj::No, x);
    }

    /// [`solve_in_place`](Self::solve_in_place) for a caller that owns no buffer.
    pub(crate) fn solve_vec(&self, b: &[f64]) -> Vec<f64> {
        let mut x = b.to_vec();
        self.solve_in_place(&mut x);
        x
    }

    /// Refuse `a`, the matrix factorized, if it is singular to rounding: what
    /// [`SolveOptions::check_singular`] asks of [`factorize_csr`], done later.
    pub(super) fn check(
        &self,
        a: &CsrMatrix<f64>,
        symmetric: bool,
        unknowns: &Unknowns,
    ) -> Result<()> {
        let (offsets, cols, vals) = a.csr_data();
        let transposed = (!symmetric).then(|| transpose_to_csc(a.nrows(), offsets, cols, vals));
        let (col_ptr, row_idx, values) = match &transposed {
            Some((ptr, idx, v)) => (&ptr[..], &idx[..], &v[..]),
            None => (offsets, cols, vals),
        };
        unknowns.check(col_ptr, row_idx, values, self.factors.core())
    }

    /// Which factorization ran — `"cholesky"`, `"ldlt"`, `"ldmt"` or `"lu"`.
    ///
    /// The one way to observe the attempt's outcome without reading printed
    /// text: what the tests assert on, and what the verbose modes report.
    pub(crate) fn method(&self) -> &'static str {
        match self.factors {
            Factors::Cholesky(_) => "cholesky",
            Factors::Ldlt(_) => "ldlt",
            Factors::Ldmt(_) => "ldmt",
            Factors::Lu(_) => "lu",
        }
    }

    /// Whether this is the factorization `options` ask for: a cached one is
    /// reused only then, so asking for a Cholesky after an LU attempts it, and
    /// asking for the check after an unchecked one makes it.
    pub(crate) fn answers(&self, options: &SolveOptions) -> bool {
        matches!(
            (&self.factors, options.method),
            (Factors::Lu(_), SolveMethod::Lu)
                | (Factors::Ldlt(_), SolveMethod::Ldlt)
                | (Factors::Ldmt(_), SolveMethod::Ldmt)
                | (Factors::Cholesky(_), SolveMethod::Cholesky)
        ) && (self.checked || !options.check_singular)
    }
}

/// Transpose a square CSR into CSC arrays, by counting sort.
///
/// Columns come out **sorted** for free: the outer loop walks rows in
/// increasing order, so each column receives its row indices in increasing
/// order — which is exactly the invariant [`SymbolicSparseColMatRef::new_checked`]
/// demands. Nothing is sorted, nothing is deduplicated: a CSR that already
/// holds each `(row, col)` once transposes into a CSC that does too.
///
/// Sequential on purpose. The scatter pass carries one cursor per column, which
/// a parallel split would have to partition and merge, for an O(nnz) pass that
/// costs a fraction of the factorization it feeds.
pub(super) fn transpose_to_csc(
    n: usize,
    offsets: &[usize],
    cols: &[usize],
    vals: &[f64],
) -> (Vec<usize>, Vec<usize>, Vec<f64>) {
    let nnz = cols.len();
    let mut col_ptr = vec![0usize; n + 1];
    for &c in cols {
        col_ptr[c + 1] += 1;
    }
    for j in 0..n {
        col_ptr[j + 1] += col_ptr[j];
    }
    let mut cursor = col_ptr[..n].to_vec();
    let mut row_idx = vec![0usize; nnz];
    let mut out = vec![0.0f64; nnz];
    for r in 0..n {
        for k in offsets[r]..offsets[r + 1] {
            let j = cols[k];
            let p = cursor[j];
            row_idx[p] = r;
            out[p] = vals[k];
            cursor[j] = p + 1;
        }
    }
    (col_ptr, row_idx, out)
}

/// Factorize a square matrix, given in **CSR** form (faer). The single place the
/// → faer handover lives, so both the Lagrange and the elimination solvers share
/// one implementation — and one reading of the symmetry flag.
///
/// `symmetric` is what the caller guarantees about the **array**, and it decides
/// two things: whether the CSR arrays can be handed over as their own CSC
/// without a turnaround, and whether an `L·D·Lᵀ` or a Cholesky may be attempted
/// at all.
///
/// Takes the three CSR arrays **borrowed** rather than a `CscMatrix`, and hands
/// faer a borrowed [`SparseColMatRef`] rather than an owned matrix built from
/// triplets. Neither a CSR→CSC materialisation, nor a `Vec<Triplet>` (24 bytes
/// per non-zero), nor the index-sorting array faer would allocate to put it
/// back in order, nor an owned `SparseColMat` is held **during `sp_lu`** —
/// the moment the factorization allocates its own factors. Only the
/// counting-sort transpose below remains, and only for an unsymmetric matrix.
///
/// `unknowns` names the columns: the `L·D·Lᵀ` and the `L·D·Mᵀ` recognize the
/// multipliers by it, and the error of [`SolveOptions::check_singular`] names an
/// unknown left free.
///
/// The caller's arrays must satisfy what faer checks: offsets non-decreasing,
/// and each row's column indices strictly increasing (sorted, no duplicate).
/// Both the assembled pattern ([`crate::ops::scatter::build_pattern`]) and
/// `nalgebra_sparse::CsrMatrix` guarantee this.
pub(crate) fn factorize_csr(
    n: usize,
    offsets: &[usize],
    cols: &[usize],
    vals: &[f64],
    symmetric: bool,
    unknowns: &Unknowns,
    options: &SolveOptions,
) -> Result<Factored> {
    let start = std::time::Instant::now();
    if n == 0 {
        return Err(PyrucastError::Message("solve: matrix is empty".into()));
    }
    if offsets.len() != n + 1 {
        return Err(PyrucastError::Message(format!(
            "solve: matrix must be square; got {} row offset(s) for {n} column(s)",
            offsets.len()
        )));
    }
    // A symmetric matrix is its own CSC — `CSR(A)` is bit-for-bit `CSC(Aᵀ)`, and
    // `Aᵀ = A` — so the turnaround, and the second full copy of the matrix that
    // comes with it, are skipped. This is the whole point of carrying the flag:
    // the peak alongside the factorization drops from two copies to one.
    //
    // What makes this sound is upstream: a matrix that declares itself symmetric
    // has its two global DOF orders built in **one conjugate walk**, rank for
    // rank, so the flag describes the assembled array and not merely the
    // operator behind it (`Matrix::collect_conjugate_dof_keys`).
    //
    // The `L·D·Mᵀ` reads the rows as they are, and only its check the columns.
    let method = options.method;
    let by_columns = method != SolveMethod::Ldmt || options.check_singular;
    let transposed = (!symmetric && by_columns).then(|| transpose_to_csc(n, offsets, cols, vals));
    let (col_ptr, row_idx, values) = match &transposed {
        Some((ptr, idx, v)) => (&ptr[..], &idx[..], &v[..]),
        None => (offsets, cols, vals),
    };
    // faer cannot catch this one: the LDLt and the Cholesky read a single
    // triangle, so on a non-symmetric matrix they do not fail — they quietly use
    // the half they were handed. The refusal has to come from here.
    if !symmetric && matches!(method, SolveMethod::Ldlt | SolveMethod::Cholesky) {
        return Err(PyrucastError::Message(format!(
            "solve: method \"{}\" needs a symmetric matrix, and this one does not \
             declare itself symmetric. It reads only one triangle, so it would not \
             fail on the other half — it would quietly use the wrong one. Solve with \
             the LDMt or the LU, or fix the model's symmetry declaration.",
            method.name()
        )));
    }
    // For the methods that place them after the unknowns they bind.
    let multipliers = dofs_named(MULTIPLIER, unknowns.vars, unknowns.keys);
    let factors = match method {
        SolveMethod::Lu => Factors::Lu(lu_of(n, col_ptr, row_idx, values)?),
        SolveMethod::Ldlt => {
            let ldlt = SparseLdlt::new(n, col_ptr, row_idx, values, &multipliers);
            Factors::Ldlt(ldlt.map_err(|e| {
                PyrucastError::Message(format!("solve: LDLt could not be set up: {e:?}"))
            })?)
        }
        SolveMethod::Ldmt => Factors::Ldmt(SparseLdmt::new(n, offsets, cols, vals, &multipliers)?),
        SolveMethod::Cholesky => Factors::Cholesky(cholesky_of(n, col_ptr, row_idx, values)?),
    };
    let out = Factored {
        factors,
        checked: options.check_singular,
    };
    if let Factors::Ldlt(_) | Factors::Ldmt(_) = out.factors {
        let error = backward_error(offsets, cols, vals, &out);
        // A NaN is the trace of a zero pivot.
        if error.is_nan() || error > MAX_BACKWARD_ERROR {
            return Err(PyrucastError::Message(format!(
                "solve: {} failed (matrix is singular, or needs pivots this method does \
                 not look for): it misses a known solution by {error:.0e}. The LU looks \
                 for its pivots in the whole matrix.",
                out.method()
            )));
        }
    }
    // After the trial, so as to judge the matrix on factors that solve it.
    if options.check_singular {
        unknowns.check(col_ptr, row_idx, values, out.factors.core())?;
    }
    report(options, n, cols.len(), &out, start);
    Ok(out)
}

/// The largest [`backward_error`] accepted from a factorization that searches
/// its pivots inside a block of columns only. A sound one is within a few
/// orders of magnitude of rounding, `1e-16`.
const MAX_BACKWARD_ERROR: f64 = 1e-10;

/// How far `factored` is from solving `A·x = b`, on a right-hand side whose
/// solution is known: the largest residual, relative to `‖A‖·‖x‖ + ‖b‖`. It
/// costs one substitution.
///
/// That solution differs from one unknown to the next. On a uniform one, most
/// of `b` would be zero, a stiffness being blind to a uniform field, and an
/// error on the difference of two unknowns would not show.
fn backward_error(offsets: &[usize], cols: &[usize], vals: &[f64], factored: &Factored) -> f64 {
    let row = |i: usize| {
        let span = offsets[i]..offsets[i + 1];
        std::iter::zip(&cols[span.clone()], &vals[span])
    };
    let n = offsets.len() - 1;
    let known: Vec<f64> = (0..n).map(|i| (i as f64).sin() + 2.0).collect();
    let b: Vec<f64> = (0..n)
        .map(|i| row(i).map(|(&j, v)| v * known[j]).sum())
        .collect();
    let x = factored.solve_vec(&b);
    if x.iter().any(|v| !v.is_finite()) {
        return f64::NAN;
    }
    let largest = |it: &mut dyn Iterator<Item = f64>| it.fold(0.0, |m: f64, v| m.max(v.abs()));
    let norm_a = largest(&mut (0..n).map(|i| row(i).map(|(_, v)| v.abs()).sum()));
    let residual = largest(&mut (0..n).map(|i| b[i] - row(i).map(|(&j, v)| v * x[j]).sum::<f64>()));
    let scale = norm_a * largest(&mut x.iter().copied()) + largest(&mut b.iter().copied());
    residual / scale
}

/// Account for one factorization, at the level the caller asked for.
fn report(
    options: &SolveOptions,
    n: usize,
    nnz: usize,
    factored: &Factored,
    start: std::time::Instant,
) {
    if let Verbosity::Silent = options.verbosity {
        return;
    }
    print!("solve: {n} DOF, {nnz} nnz, {}", factored.method());
    if let Verbosity::Detailed = options.verbosity {
        print!(" — factorized in {:.2?}", start.elapsed());
    }
    println!();
}

/// `L·Lᵀ` of a symmetric matrix given as borrowed CSC arrays.
///
/// Only one triangle is read — `Lower` and `Upper` are interchangeable here,
/// both being present and equal in a matrix this crate assembles, so the choice
/// is arbitrary.
fn cholesky_of(
    n: usize,
    col_ptr: &[usize],
    row_idx: &[usize],
    values: &[f64],
) -> Result<SparseLlt> {
    let symbolic = SymbolicSparseColMatRef::<usize>::new_checked(n, n, col_ptr, None, row_idx);
    SparseColMatRef::<usize, f64>::new(symbolic, values)
        .sp_cholesky(faer::Side::Lower)
        .map_err(|e| {
            PyrucastError::Message(match e {
                LltError::Numeric(
                    faer::linalg::cholesky::llt::factor::LltError::NonPositivePivot { index },
                ) => format!(
                    "solve: Cholesky refused this matrix at pivot {index} — it is not \
                     positive definite. A Lagrange saddle-point never is; solve it with \
                     the LDLt or the LU, or eliminate the constraints first."
                ),
                other => format!("solve: Cholesky could not be set up: {other:?}"),
            })
        })
}

/// `L·U` of a matrix given as borrowed CSC arrays.
pub(super) fn lu_of(
    n: usize,
    col_ptr: &[usize],
    row_idx: &[usize],
    values: &[f64],
) -> Result<SparseLu> {
    // `new_checked` walks the arrays once, allocating nothing, and panics on a
    // malformed one. Kept rather than its unchecked twin: one O(nnz) pass buys
    // an invariant the factorization would otherwise trust blindly, for a
    // fraction of what the factorization itself costs.
    let symbolic = SymbolicSparseColMatRef::<usize>::new_checked(n, n, col_ptr, None, row_idx);
    SparseColMatRef::<usize, f64>::new(symbolic, values)
        .sp_lu()
        .map_err(|e| PyrucastError::Message(format!("solve: LU failed (singular?): {e:?}")))
}

/// Which factorization a solve should run. The caller chooses; nothing is
/// attempted and retried behind their back, because the case that fails is the
/// common one — every multiplier boundary condition assembles a saddle-point —
/// and the failed attempt would be paid on each factorization. The enum leaves
/// room for an iterative back-end without changing the `solve` call sites.
///
/// ```
/// # use pyrucast::models::symmetry::MaterialSymmetry;
/// # use pyrucast::aggregate::Aggregate;
/// # use pyrucast::atoms::{ElementType, Node};
/// # use pyrucast::containers::field::SubField;
/// # use pyrucast::containers::finite_element_space::FiniteElementSpace;
/// # use pyrucast::containers::mesh::{Mesh, SubMesh};
/// # use pyrucast::containers::model::Model;
/// # use pyrucast::containers::node_field::NodeField;
/// # use pyrucast::coords::Coords;
/// # use pyrucast::handle::Handle;
/// # use pyrucast::models::RelationSense;
/// # use pyrucast::ops::{element_field, matrix, mesh, solver};
/// # let coords = Handle::new(Coords::new(1).unwrap());
/// # let n: Vec<Node> = (0..3)
/// #     .map(|i| Node::create_in(coords.clone(), &[i as f64 / 2.0]).unwrap())
/// #     .collect();
/// # let mut sm = SubMesh::new(coords.clone(), ElementType::SEG2);
/// # for i in 0..2 { sm.add_cell(&[n[i].id(), n[i + 1].id()]).unwrap(); }
/// # let fes = FiniteElementSpace::lagrange1(&Mesh::from_submesh(sm)).unwrap();
/// # let impose = mesh::poi1_from_nodes(&n[..1]).unwrap();
/// # let cible = model::heat_conduction(&fes, MaterialSymmetry::Isotropic).unwrap();
/// # let modele = model::heat_conduction(&fes, MaterialSymmetry::Isotropic).unwrap()
/// #     .union(&model::dirichlet(&impose, &cible, "T",
/// #                              RelationSense::Equality).unwrap()).unwrap();
/// # let materiaux = element_field::material_field(&modele, &[("k", 1.0)]).unwrap();
/// # let k = matrix::stiffness(&modele, &materiaux).unwrap();
/// # let charge = NodeField::from_submesh(&modele.multiplier_mesh().get(0).unwrap(),
/// #                                      vec!["imposed".into()]).unwrap();
/// # charge.get(0).unwrap().write().add_to_component("imposed", 100.0).unwrap();
/// # use pyrucast::ops::solver::{SolveMethod, SolveOptions};
/// # use pyrucast::ops::model;
/// // The LU takes any square matrix, and is what a solve runs unless told
/// // otherwise.
/// assert_eq!(SolveMethod::default(), SolveMethod::Lu);
/// let o = SolveOptions { method: SolveMethod::Lu, cache: false, ..Default::default() };
/// assert!(solver::solve_with_options(&k, &charge, &o).is_ok());
///
/// // This one is clamped by a Lagrange multiplier: symmetric, but **indefinite**.
/// // Cholesky refuses it, and says where.
/// let c = SolveOptions { method: SolveMethod::Cholesky, cache: false, ..Default::default() };
/// let err = solver::solve_with_options(&k, &charge, &c).unwrap_err().to_string();
/// assert!(err.contains("positive definite"), "{err}");
///
/// // The LDLt takes it: symmetric is all it asks.
/// let d = SolveOptions { method: SolveMethod::Ldlt, cache: false, ..Default::default() };
/// let u = solver::solve_with_options(&k, &charge, &d)?;
/// assert!((u.value(n[2].id(), "T")? - 100.0).abs() < 1e-9);
/// # Ok::<(), pyrucast::PyrucastError>(())
/// ```
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SolveMethod {
    /// Sparse LU with partial pivoting (faer, multithreaded). Works on any
    /// square matrix, and is what a solve does unless told otherwise.
    #[default]
    Lu,
    /// Sparse `L·D·Lᵀ`, for any **symmetric** matrix, definite or not: one
    /// triangle of factors where the LU stores two, under an ordering made for
    /// symmetric patterns. A system with Lagrange multipliers admits it.
    ///
    /// Each relation first stiffens the unknowns it binds: the solution is the
    /// same, and no part of the structure is left free to move. Pivots are then
    /// searched inside a block of columns factorized together, not across the
    /// whole matrix as the LU does. Each factorization is therefore tried on a
    /// system of known solution, and refused if it misses it.
    Ldlt,
    /// Sparse `L·D·Mᵀ`, for a matrix whose **non-zeros sit symmetrically** while
    /// its values do not: the tangent of a non-associated flow, with Lagrange
    /// multipliers or not. Two triangles of factors as in the LU, of a similar
    /// size, smaller or larger with the mesh: what it saves is the memory the
    /// factorization takes at its peak. The ordering, the search of the pivots
    /// and the trial are those of the `L·D·Lᵀ`.
    ///
    /// Every matrix assembled from models has such non-zeros. One that does not
    /// is refused.
    Ldmt,
    /// Sparse Cholesky (`L·Lᵀ`). Half the factors of an LU, no pivot search,
    /// AMD ordering instead of COLAMD — but only a **symmetric positive
    /// definite** matrix admits one, and asking for it is asserting that.
    ///
    /// A non-positive pivot comes back as an error naming where it refused: a
    /// Lagrange saddle-point is symmetric but indefinite and will always refuse,
    /// whereas the system an [elimination](crate::ops::solver::RelationMethod::Eliminate)
    /// reduces it to carries no multiplier DOF and usually accepts.
    Cholesky,
}

/// How much a solve says about what it did.
///
/// A solve is an **action**, not an object: there is nothing to inspect with
/// [`Dump`](crate::dump::Dump) afterwards. What is useful is for the solve to
/// account for itself as it goes — which method it settled on, and what it
/// cost. Printed to stdout, as `Dump::dump` already does; this crate carries no
/// logging dependency.
///
/// ```
/// # use pyrucast::ops::solver::Verbosity;
/// # use pyrucast::named::Named;
/// assert_eq!(Verbosity::default(), Verbosity::Silent);
/// assert_eq!(Verbosity::parse("brief")?, Verbosity::Brief);
/// # Ok::<(), pyrucast::PyrucastError>(())
/// ```
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Verbosity {
    /// Say nothing.
    #[default]
    Silent,
    /// One line per solve: size, non-zero count, and the method used.
    Brief,
    /// The same, plus what each phase cost.
    ///
    /// Not the size of the factors: faer's `SymbolicLlt` keeps its inner
    /// symbolic private, so the `len_val` that would give it exactly is out of
    /// reach without dropping to the low-level API.
    Detailed,
}

impl crate::named::Named for Verbosity {
    const LABEL: &'static str = "verbosity";
    const VALUES: &'static [Self] = &[Verbosity::Silent, Verbosity::Brief, Verbosity::Detailed];

    fn name(self) -> &'static str {
        match self {
            Verbosity::Silent => "silent",
            Verbosity::Brief => "brief",
            Verbosity::Detailed => "detailed",
        }
    }
}

impl crate::named::Named for SolveMethod {
    const LABEL: &'static str = "solver method";
    const VALUES: &'static [Self] = &[
        SolveMethod::Lu,
        SolveMethod::Ldlt,
        SolveMethod::Ldmt,
        SolveMethod::Cholesky,
    ];

    fn name(self) -> &'static str {
        match self {
            SolveMethod::Lu => "lu",
            SolveMethod::Ldlt => "ldlt",
            SolveMethod::Ldmt => "ldmt",
            SolveMethod::Cholesky => "cholesky",
        }
    }
}

/// A reusable sparse factorization of a [`Matrix`], plus the DOF layout
/// needed to map a right-hand side in and a solution out. Cached transparently
/// inside the `Matrix` (see [`SolveOptions::cache`]); derived, non-serialized
/// state — never persisted.
pub(super) struct Factorization {
    factored: Factored,
    /// The row numbering the factorization is valid for, in packed form: a
    /// materialised `(NodeId, String)` list would hold one heap allocation per
    /// degree of freedom for the whole life of the cached factorization.
    /// Shared with the matrix it was computed from, not copied: the numbering
    /// outlives neither of them separately, and a factorization cached for the
    /// life of a solve loop has no reason to hold its own eight bytes per DOF.
    vars: Arc<Vec<String>>,
    row_keys: Arc<Vec<DofKey>>,
    /// The unknowns balanced and the relations brought to their scale before
    /// factorizing (see `scaling`) — `None` when that changes nothing: the
    /// matrix is then factorized as assembled.
    scaling: Option<SystemScaling>,
}

impl Factorization {
    /// Factorize `matrix` (must be square and assembled) with the method
    /// `options` names.
    pub(super) fn new(matrix: &Matrix, options: &SolveOptions) -> Result<Self> {
        let vars = matrix.dof_vars();
        let (row_keys, col_keys) = matrix.dof_key_orders()?;
        let n_cols = col_keys.len();
        if row_keys.len() != n_cols {
            return Err(PyrucastError::Message(format!(
                "solve: matrix must be square; got {}×{}",
                row_keys.len(),
                n_cols
            )));
        }
        // Borrowed straight from the assembled CSR: the matrix is handed to
        // faer without ever being materialised in another form — and, when the
        // matrix declares itself symmetric, without even being turned around.
        let (offsets, cols, vals) = matrix.csr_arrays()?;
        // A system is factorized balanced — its unknowns to a unit diagonal, its
        // relations to their scale (see `scaling`): the values are then copied
        // once, scaled.
        let scaling = SystemScaling::of(&vars, &row_keys, &col_keys, offsets, cols, vals);
        let unknowns = Unknowns {
            vars: &vars,
            keys: &col_keys,
        };
        let factored = match &scaling {
            Some(scale) => factorize_csr(
                row_keys.len(),
                offsets,
                cols,
                &scale.scale_csr(offsets, cols, vals),
                matrix.symmetric() && scale.is_symmetric(),
                &unknowns,
                options,
            )?,
            None => factorize_csr(
                row_keys.len(),
                offsets,
                cols,
                vals,
                matrix.symmetric(),
                &unknowns,
                options,
            )?,
        };
        Ok(Self {
            factored,
            vars,
            row_keys,
            scaling,
        })
    }

    /// Solve `A·x = b` for one right-hand side (descent/back-substitution only;
    /// a scaled saddle-point scales `b` on the way in and `x` on the way out).
    fn solve_vec(&self, b: &[f64]) -> Vec<f64> {
        let mut x = b.to_vec();
        self.solve_in_place(&mut x);
        x
    }

    /// The balancing the matrix was factorized with (see `scaling`), `None`
    /// when it changed nothing.
    pub(super) fn scaling(&self) -> Option<&SystemScaling> {
        self.scaling.as_ref()
    }

    /// [`solve_vec`](Self::solve_vec) in the caller's buffer: `b` becomes `x`.
    pub(super) fn solve_in_place(&self, b: &mut [f64]) {
        match &self.scaling {
            Some(scale) => {
                scale.scale_rhs(b);
                self.factored.solve_in_place(b);
                scale.unscale_solution(b);
            }
            None => self.factored.solve_in_place(b),
        }
    }

    /// Which factorization this one turned out to be — `"cholesky"`, `"ldlt"`, `"ldmt"` or `"lu"`.
    ///
    /// The one way to observe the attempt's outcome without reading printed
    /// text; the verbose modes report it, tests assert on it.
    #[cfg(test)]
    pub(crate) fn method(&self) -> &'static str {
        self.factored.method()
    }
}

/// The LU path of [`super::solve`]: the factorization cached on the matrix
/// (or made afresh), the substitution, and the solution wrapped on the
/// blocks' column supports.
pub(super) fn solve(
    matrix: &Matrix,
    rhs: &NodeField,
    options: &SolveOptions,
    cancel: &dyn Cancel,
) -> Result<NodeField> {
    cancel.check()?;

    // ── Step 1 — obtain the factorization (cached or fresh) ────────────
    let fact: Arc<Factorization> = if options.cache {
        match matrix.cached_factorization::<Factorization>() {
            Some(f) if f.factored.answers(options) => f,
            _ => {
                let f = Arc::new(Factorization::new(matrix, options)?);
                matrix.store_factorization(f.clone());
                f
            }
        }
    } else {
        Arc::new(Factorization::new(matrix, options)?)
    };
    cancel.check()?;

    // ── Step 2 — build the b vector at the row DOFs ────────────────────
    // "No zone defines this DOF" means "no imposed value here" — zero.
    let b = rhs.gather_keys(&fact.row_keys, &fact.vars);

    // ── Step 3 — substitution ──────────────────────────────────────────
    let x = fact.solve_vec(&b);
    // A singular matrix factorizes with a zero pivot; the back-substitution
    // then divides by it, yielding non-finite entries: an error, rather than a
    // garbage field.
    if x.iter().any(|v| !v.is_finite()) {
        return Err(PyrucastError::Message(format!(
            "solve: {} failed (matrix is singular)",
            fact.factored.method()
        )));
    }
    cancel.check()?;

    // ── Step 4 — wrap the solution into a NodeField on the blocks' supports ──
    // One zone per distinct column support, sharing the block's own POI1 handle
    // (no submesh rebuilt); `x` is in `fact.col_dofs` order, which is the
    // assembled column order (`Factorization::new` reads `matrix.col_dofs()`).
    matrix.field_from_col_values(&x)
}

// ─── Unit tests ────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use crate::aggregate::Aggregate;
    use crate::atoms::ElementType;
    use crate::atoms::Node;
    use crate::containers::element_field::SubElementField;
    use crate::containers::field::SubField;
    use crate::containers::finite_element_space::FiniteElementSpace;
    use crate::containers::matrix::Symmetry;
    use crate::containers::mesh::Mesh;
    use crate::containers::mesh::SubMesh;
    use crate::containers::model::{Model, SubModel};
    use crate::containers::node_field::SubNodeField;
    use crate::coords::Coords;
    use crate::handle::Handle;
    use crate::models::symmetry::MaterialSymmetry;

    /// 1-D Poisson `-u'' = 0` on `[0, 1]` with `u(0) = 0` and `u(1) = 1`,
    /// discretized with `n` SEG2 elements. The analytical solution is
    /// `u(x) = x`. Lagrange multipliers at the boundary represent the
    /// boundary heat flux: `+1` at x=0, `-1` at x=1 (outward normal
    /// conventions).
    #[test]
    fn poisson_1d_dirichlet_at_both_ends_recovers_linear_solution() {
        let n_elems = 4;
        let h = 1.0 / n_elems as f64;
        let coords = Handle::new(Coords::new(1).unwrap());
        let nodes: Vec<Node> = (0..=n_elems)
            .map(|i| Node::create_in(coords.clone(), &[i as f64 * h]).unwrap())
            .collect();

        // Mesh.
        let mut mesh = Mesh::from_submesh(SubMesh::new(coords.clone(), ElementType::SEG2));
        for i in 0..n_elems {
            mesh.add_cell(&[nodes[i].id(), nodes[i + 1].id()]).unwrap();
        }
        let fes = FiniteElementSpace::lagrange1(&mesh).unwrap();
        let sub = fes.get(0).unwrap();

        // k = 1 uniform.
        let mut mat = SubElementField::new(sub.clone(), vec!["k".into()]).unwrap();
        mat.set_uniform("k", 1.0).unwrap();
        let mut materials = crate::containers::element_field::ElementField::empty();
        materials.add_sub(Handle::new(mat)).unwrap();

        // Model.
        let mut model = Model::empty();
        model
            .add_sub(Handle::new(
                SubModel::heat_conduction(sub, MaterialSymmetry::Isotropic).unwrap(),
            ))
            .unwrap();
        let imposed_left =
            Mesh::from_submesh(SubMesh::poi1_from_nodes(std::slice::from_ref(&nodes[0])).unwrap());
        let imposed_right = Mesh::from_submesh(
            SubMesh::poi1_from_nodes(std::slice::from_ref(&nodes[n_elems])).unwrap(),
        );
        let left_dir = SubModel::dirichlet(&imposed_left, &model, "T", Default::default()).unwrap();
        let right_dir =
            SubModel::dirichlet(&imposed_right, &model, "T", Default::default()).unwrap();
        let mult_left = left_dir.multiplier_nodes()[0];
        let mult_right = right_dir.multiplier_nodes()[0];
        model.add_sub(Handle::new(left_dir)).unwrap();
        model.add_sub(Handle::new(right_dir)).unwrap();

        // Build rhs: T_left = 0 at mult_left, T_right = 1 at mult_right
        // (imposed value goes to the "imposed" slot).
        let mut rhs_sm = SubMesh::new(coords.clone(), ElementType::POI1);
        rhs_sm.add_cell(&[mult_left]).unwrap();
        rhs_sm.add_cell(&[mult_right]).unwrap();
        let rhs_sm_h = Handle::new(rhs_sm);
        let mut rhs = SubNodeField::from_poi1(&rhs_sm_h, vec!["imposed".into()]).unwrap();
        rhs.set_value(mult_left, "imposed", 0.0).unwrap();
        rhs.set_value(mult_right, "imposed", 1.0).unwrap();
        let rhs = NodeField::from_sub(rhs);

        // Assemble + solve.
        let k = crate::ops::matrix::stiffness(&model, &materials).unwrap();
        let solution = crate::ops::solver::solve(&k, &rhs).unwrap();

        // Verify T at every node equals its physical coordinate.
        let tol = 1e-10;
        for (i, node) in nodes.iter().enumerate() {
            let expected = i as f64 * h;
            let got = solution.value(node.id(), "T").unwrap();
            assert!(
                (got - expected).abs() < tol,
                "T at node {i}: got {got}, expected {expected}"
            );
        }
        // Verify the boundary fluxes (Lagrange multipliers).
        let lambda_left = solution.value(mult_left, "lambda").unwrap();
        let lambda_right = solution.value(mult_right, "lambda").unwrap();
        assert!(
            (lambda_left - 1.0).abs() < tol,
            "lambda at left: got {lambda_left}, expected 1.0"
        );
        assert!(
            (lambda_right + 1.0).abs() < tol,
            "lambda at right: got {lambda_right}, expected -1.0"
        );
    }

    /// Singular matrix (Neumann everywhere) should produce a clean error.
    #[test]
    fn singular_matrix_yields_error() {
        // 2-node SEG2 with no Dirichlet → K is the discrete Laplacian
        // [[1, -1], [-1, 1]], singular (kernel = constants).
        let coords = Handle::new(Coords::new(1).unwrap());
        let a = Node::create_in(coords.clone(), &[0.0]).unwrap();
        let b = Node::create_in(coords.clone(), &[1.0]).unwrap();
        let mut mesh = Mesh::from_submesh(SubMesh::new(coords.clone(), ElementType::SEG2));
        mesh.add_cell(&[a.id(), b.id()]).unwrap();
        let fes = FiniteElementSpace::lagrange1(&mesh).unwrap();
        let sub = fes.get(0).unwrap();
        let mut mat = SubElementField::new(sub.clone(), vec!["k".into()]).unwrap();
        mat.set_uniform("k", 1.0).unwrap();
        let mut materials = crate::containers::element_field::ElementField::empty();
        materials.add_sub(Handle::new(mat)).unwrap();
        let mut model = Model::empty();
        model
            .add_sub(Handle::new(
                SubModel::heat_conduction(sub, MaterialSymmetry::Isotropic).unwrap(),
            ))
            .unwrap();
        let k = crate::ops::matrix::stiffness(&model, &materials).unwrap();

        // Build a tiny non-empty rhs on a real node so we can find the
        // Coords of the result SubNodeField.
        let mut rhs_sm = SubMesh::new(coords.clone(), ElementType::POI1);
        rhs_sm.add_cell(&[a.id()]).unwrap();
        let rhs_sm_h = Handle::new(rhs_sm);
        let rhs =
            NodeField::from_sub(SubNodeField::from_poi1(&rhs_sm_h, vec!["q".into()]).unwrap());
        // K is singular ⇒ solve must err, whichever method meets the zero pivot.
        for options in [SolveOptions::default(), ldlt()] {
            assert!(crate::ops::solver::solve_with_options(&k, &rhs, &options).is_err());
        }
    }

    /// The solution's zones live on the matrix blocks' **own** column supports
    /// (`same_object`), so consecutive solves — and any block-shaped field —
    /// align by support instead of falling into merge passthrough. Two solves
    /// on the same matrix share the very same support handles.
    #[test]
    fn solution_zones_share_the_blocks_column_supports() {
        // 1-D Poisson with one Dirichlet end (multi-block: K + C/Cᵀ).
        let coords = Handle::new(Coords::new(1).unwrap());
        let nodes: Vec<Node> = (0..3)
            .map(|i| Node::create_in(coords.clone(), &[i as f64]).unwrap())
            .collect();
        let mut mesh = Mesh::from_submesh(SubMesh::new(coords.clone(), ElementType::SEG2));
        for i in 0..2 {
            mesh.add_cell(&[nodes[i].id(), nodes[i + 1].id()]).unwrap();
        }
        let fes = FiniteElementSpace::lagrange1(&mesh).unwrap();
        let sub = fes.get(0).unwrap();
        let mut mat = SubElementField::new(sub.clone(), vec!["k".into()]).unwrap();
        mat.set_uniform("k", 1.0).unwrap();
        let mut materials = crate::containers::element_field::ElementField::empty();
        materials.add_sub(Handle::new(mat)).unwrap();
        let mut model = Model::empty();
        model
            .add_sub(Handle::new(
                SubModel::heat_conduction(sub, MaterialSymmetry::Isotropic).unwrap(),
            ))
            .unwrap();
        // Ground both ends so K-with-constraints is nonsingular.
        for end in [0usize, 2] {
            let imposed = Mesh::from_submesh(
                SubMesh::poi1_from_nodes(std::slice::from_ref(&nodes[end])).unwrap(),
            );
            model
                .add_sub(Handle::new(
                    SubModel::dirichlet(&imposed, &model, "T", Default::default()).unwrap(),
                ))
                .unwrap();
        }
        let k = crate::ops::matrix::stiffness(&model, &materials).unwrap();
        let rhs_sm = {
            let mut sm = SubMesh::new(coords.clone(), ElementType::POI1);
            sm.add_cell(&[nodes[0].id()]).unwrap();
            Handle::new(sm)
        };
        let rhs = NodeField::from_sub(SubNodeField::from_poi1(&rhs_sm, vec!["q".into()]).unwrap());

        let sol_a = crate::ops::solver::solve(&k, &rhs).unwrap();
        let sol_b = crate::ops::solver::solve(&k, &rhs).unwrap();
        sol_a.check().unwrap();

        // Each zone's support is one of the blocks' column supports.
        let block_col_supports: Vec<_> = k.iter().map(|h| h.read().col_support().clone()).collect();
        assert!(sol_a.len() > 1, "multi-block model ⇒ multi-zone solution");
        for zh in &sol_a {
            let zone_support = zh.read().support();
            assert!(
                block_col_supports
                    .iter()
                    .any(|bs| bs.same_object(&zone_support)),
                "zone support must be one of the blocks' col supports"
            );
        }
        // Consecutive solves share the same support handles (same_object),
        // so their arithmetic aligns by support.
        for (za, zb) in sol_a.iter().zip(sol_b.iter()) {
            let sa = za.read().support();
            let sb = zb.read().support();
            assert!(sa.same_object(&sb));
        }
    }

    #[test]
    fn rectangular_matrix_yields_error() {
        use crate::containers::matrix::{DofOrdering, SubMatrix};
        // 2-row support, 1-col support → 2×1 rectangular block.
        let coords = Handle::new(Coords::new(1).unwrap());
        let r0 = Node::create_in(coords.clone(), &[0.0]).unwrap();
        let r1 = Node::create_in(coords.clone(), &[1.0]).unwrap();
        let c0 = Node::create_in(coords.clone(), &[2.0]).unwrap();
        let mut row_sm = SubMesh::new(coords.clone(), ElementType::POI1);
        row_sm.add_cell(&[r0.id()]).unwrap();
        row_sm.add_cell(&[r1.id()]).unwrap();
        let mut col_sm = SubMesh::new(coords.clone(), ElementType::POI1);
        col_sm.add_cell(&[c0.id()]).unwrap();
        let mut block = SubMatrix::new(
            Handle::new(row_sm),
            Handle::new(col_sm),
            vec!["q".into()],
            vec!["T".into()],
            DofOrdering::NodesThenVars,
            Symmetry::None,
        )
        .unwrap();
        block.add_entry(r0.id(), "q", c0.id(), "T", 1.0).unwrap();
        block.add_entry(r1.id(), "q", c0.id(), "T", 1.0).unwrap();
        // 2 rows × 1 col — rectangular.
        let mut m = crate::containers::matrix::Matrix::empty();
        m.add_sub(Handle::new(block)).unwrap();
        m.assemble().unwrap();

        // Build a minimal rhs on the same coords.
        let mut rhs_sm = SubMesh::new(coords.clone(), ElementType::POI1);
        rhs_sm.add_cell(&[r0.id()]).unwrap();
        let rhs = NodeField::from_sub(
            SubNodeField::from_poi1(&Handle::new(rhs_sm), vec!["q".into()]).unwrap(),
        );
        assert!(crate::ops::solver::solve(&m, &rhs).is_err());
    }

    /// A solvable 1×1 system `2·T = b` and a rhs carrying `b` at the row DOF.
    fn tiny_system() -> (
        crate::containers::matrix::Matrix,
        NodeField,
        crate::atoms::NodeId,
    ) {
        use crate::containers::matrix::{DofOrdering, SubMatrix};
        let coords = Handle::new(Coords::new(1).unwrap());
        let a = Node::create_in(coords.clone(), &[0.0]).unwrap();
        let sm = {
            let mut sm = SubMesh::new(coords.clone(), ElementType::POI1);
            sm.add_cell(&[a.id()]).unwrap();
            Handle::new(sm)
        };
        let mut block = SubMatrix::new(
            sm.clone(),
            sm.clone(),
            vec!["q".into()],
            vec!["T".into()],
            DofOrdering::NodesThenVars,
            Symmetry::None,
        )
        .unwrap();
        block.add_entry(a.id(), "q", a.id(), "T", 2.0).unwrap();
        let mut m = crate::containers::matrix::Matrix::empty();
        m.add_sub(Handle::new(block)).unwrap();
        m.assemble().unwrap();

        let mut rhs = SubNodeField::from_poi1(&sm, vec!["q".into()]).unwrap();
        rhs.set_value(a.id(), "q", 6.0).unwrap();
        (m, NodeField::from_sub(rhs), a.id())
    }

    /// A symmetric **positive definite** matrix: a 5-point Laplacian with a
    /// strictly dominant diagonal, the same shape `benches/parallel.rs`
    /// factorizes. Cholesky must take it — and the solution must be right.
    fn spd_grid(n: usize) -> (crate::containers::matrix::Matrix, NodeField) {
        use crate::containers::matrix::{DofOrdering, SubMatrix, Symmetry};
        let coords = Handle::new(Coords::new(2).unwrap());
        let ids: Vec<crate::atoms::NodeId> = (0..=n)
            .flat_map(|j| (0..=n).map(move |i| (i, j)))
            .map(|(i, j)| {
                Node::create_in(coords.clone(), &[i as f64, j as f64])
                    .unwrap()
                    .id()
            })
            .collect();
        let at = |i: usize, j: usize| ids[j * (n + 1) + i];
        let sm = {
            let mut sm = SubMesh::new(coords.clone(), ElementType::POI1);
            for &id in &ids {
                sm.add_cell(&[id]).unwrap();
            }
            Handle::new(sm)
        };
        let mut block = SubMatrix::new(
            sm.clone(),
            sm.clone(),
            vec!["q".into()],
            vec!["T".into()],
            DofOrdering::NodesThenVars,
            Symmetry::Full,
        )
        .unwrap();
        for j in 0..=n {
            for i in 0..=n {
                let c = at(i, j);
                let mut neighbours = Vec::with_capacity(4);
                if i > 0 {
                    neighbours.push(at(i - 1, j));
                }
                if i < n {
                    neighbours.push(at(i + 1, j));
                }
                if j > 0 {
                    neighbours.push(at(i, j - 1));
                }
                if j < n {
                    neighbours.push(at(i, j + 1));
                }
                for &m in &neighbours {
                    block.add_entry(c, "q", m, "T", -1.0).unwrap();
                }
                // diag = #neighbours + 1 ⇒ strictly dominant ⇒ positive definite.
                block
                    .add_entry(c, "q", c, "T", neighbours.len() as f64 + 1.0)
                    .unwrap();
            }
        }
        let mut m = crate::containers::matrix::Matrix::empty();
        m.add_sub(Handle::new(block)).unwrap();
        m.assemble().unwrap();

        let mut rhs = SubNodeField::from_poi1(&sm, vec!["q".into()]).unwrap();
        for &id in &ids {
            rhs.set_value(id, "q", 1.0).unwrap();
        }
        (m, NodeField::from_sub(rhs))
    }

    /// Asking for a Cholesky on a matrix that admits one.
    #[test]
    fn an_spd_system_is_factorized_by_cholesky() {
        let (m, _) = spd_grid(4);
        assert!(m.symmetric(), "the fixture must declare itself symmetric");
        let f = Factorization::new(&m, &cholesky()).unwrap();
        assert_eq!(f.method(), "cholesky");
    }

    fn cholesky() -> SolveOptions {
        SolveOptions {
            method: SolveMethod::Cholesky,
            ..Default::default()
        }
    }

    fn ldmt() -> SolveOptions {
        SolveOptions {
            method: SolveMethod::Ldmt,
            ..Default::default()
        }
    }

    fn ldlt() -> SolveOptions {
        SolveOptions {
            method: SolveMethod::Ldlt,
            ..Default::default()
        }
    }

    /// A Cholesky and an `L·D·Lᵀ` read one triangle, so on a non-symmetric
    /// matrix they do not fail — they quietly use the half they were handed.
    /// faer cannot catch that, so the refusal comes from us, before anything is
    /// factorized.
    #[test]
    fn one_triangle_methods_refuse_a_matrix_that_declares_no_symmetry() {
        let (m, _, _) = tiny_system();
        assert!(!m.symmetric());
        for options in [cholesky(), ldlt()] {
            let Err(err) = Factorization::new(&m, &options) else {
                panic!("a matrix declaring no symmetry must be refused");
            };
            assert!(err.to_string().contains("symmetric"), "{err}");
        }
    }

    /// A conduction bar clamped at one end by a **Lagrange multiplier** — the
    /// shape every clamped beam of this repo assembles, and the reason a
    /// Cholesky cannot be the default: symmetric, and indefinite.
    fn clamped_bar() -> crate::containers::matrix::Matrix {
        let coords = Handle::new(Coords::new(1).unwrap());
        let nodes: Vec<Node> = (0..=3)
            .map(|i| Node::create_in(coords.clone(), &[i as f64]).unwrap())
            .collect();
        let mut mesh = Mesh::from_submesh(SubMesh::new(coords.clone(), ElementType::SEG2));
        for i in 0..3 {
            mesh.add_cell(&[nodes[i].id(), nodes[i + 1].id()]).unwrap();
        }
        let fes = FiniteElementSpace::lagrange1(&mesh).unwrap();
        let sub = fes.get(0).unwrap();

        let mut mat = SubElementField::new(sub.clone(), vec!["k".into()]).unwrap();
        mat.set_uniform("k", 1.0).unwrap();
        let mut materials = crate::containers::element_field::ElementField::empty();
        materials.add_sub(Handle::new(mat)).unwrap();

        let mut model = Model::empty();
        model
            .add_sub(Handle::new(
                SubModel::heat_conduction(sub, MaterialSymmetry::Isotropic).unwrap(),
            ))
            .unwrap();
        let imposed =
            Mesh::from_submesh(SubMesh::poi1_from_nodes(std::slice::from_ref(&nodes[0])).unwrap());
        let dir = SubModel::dirichlet(&imposed, &model, "T", Default::default()).unwrap();
        model.add_sub(Handle::new(dir)).unwrap();

        crate::ops::matrix::stiffness(&model, &materials).unwrap()
    }

    /// A Lagrange saddle-point — what every clamped beam in this repo assembles
    /// — is symmetric but **indefinite**: the zero block at its bottom right
    /// forbids positive-definiteness whatever the physics. Cholesky refuses it,
    /// and says where.
    #[test]
    fn a_lagrange_saddle_point_is_refused_by_cholesky() {
        let m = clamped_bar();
        assert!(
            m.symmetric(),
            "a stiffness with its Dirichlet pair is symmetric"
        );
        // The LU takes it without blinking.
        let f = Factorization::new(&m, &SolveOptions::default()).unwrap();
        assert_eq!(f.method(), "lu");

        let Err(err) = Factorization::new(&m, &cholesky()) else {
            panic!("an indefinite saddle-point must be refused by Cholesky");
        };
        let err = err.to_string();
        assert!(err.contains("positive definite"), "{err}");
        assert!(err.contains("pivot"), "the message must say where: {err}");
    }

    /// The `L·D·Mᵀ` works on one pattern for its two triangles: a non-zero
    /// without its counterpart would have no place in them.
    #[test]
    fn ldmt_refuses_a_non_zero_without_its_counterpart() {
        let (offsets, cols, vals) = ([0, 2, 3], [0, 1, 1], [1.0, 2.0, 3.0]);
        let unknowns = Unknowns {
            vars: &[],
            keys: &[],
        };
        let Err(err) = factorize_csr(2, &offsets, &cols, &vals, false, &unknowns, &ldmt()) else {
            panic!("a one-sided non-zero must be refused");
        };
        assert!(err.to_string().contains("symmetrically"), "{err}");
    }

    /// Every unknown starts on a pivot far below its couplings, and the ones
    /// eliminated first meet it in a block of columns where nothing better
    /// stands. The LU goes and fetches a pivot elsewhere; the `L·D·Lᵀ` cannot,
    /// and must say so rather than hand back a wrong solution.
    #[test]
    fn a_factorization_that_lost_its_accuracy_is_refused() {
        let side: usize = 20;
        let n = side * side;
        let (mut offsets, mut cols, mut vals) = (vec![0], vec![], vec![]);
        for i in 0..n {
            let (x, y) = (i % side, i / side);
            let mut row = vec![(i, 1e-18)];
            // A different coupling per edge, the same seen from both ends.
            let edge = |a: usize, b: usize| 1.0 + ((a.min(b) * 7 + a.max(b) * 13) % 10) as f64;
            for (near, j) in [
                (x > 0, i.wrapping_sub(1)),
                (x + 1 < side, i + 1),
                (y > 0, i.wrapping_sub(side)),
                (y + 1 < side, i + side),
            ] {
                if near {
                    row.push((j, edge(i, j)));
                }
            }
            row.sort_by_key(|&(j, _)| j);
            for (j, v) in row {
                cols.push(j);
                vals.push(v);
            }
            offsets.push(cols.len());
        }
        let factorize = |options: &SolveOptions| {
            // No multiplier among them, and nothing to name.
            let unknowns = Unknowns {
                vars: &[],
                keys: &[],
            };
            factorize_csr(n, &offsets, &cols, &vals, true, &unknowns, options)
        };
        let lu = factorize(&SolveOptions::default()).unwrap();
        let error = backward_error(&offsets, &cols, &vals, &lu);
        assert!(error < 1e-14, "{error:e}");

        for options in [ldlt(), ldmt()] {
            let Err(err) = factorize(&options) else {
                panic!("an inaccurate factorization must be refused");
            };
            assert!(err.to_string().contains("this method does not"), "{err}");
        }
    }

    /// The LU and the Cholesky answer the same question. On a matrix that admits
    /// both, they must agree — to rounding, being different factorizations.
    #[test]
    fn both_methods_agree_on_a_matrix_that_admits_both() {
        let (m, rhs) = spd_grid(3);
        let node = m.row_mesh().unwrap().node(0, 0, 0).unwrap().id();
        let by_lu =
            crate::ops::solver::solve_with_options(&m, &rhs, &SolveOptions::default()).unwrap();
        let by_llt = crate::ops::solver::solve_with_options(&m, &rhs, &cholesky()).unwrap();
        let (a, b) = (
            by_lu.value(node, "T").unwrap(),
            by_llt.value(node, "T").unwrap(),
        );
        assert!((a - b).abs() <= 1e-10 * (1.0 + a.abs()), "{a} vs {b}");
    }

    #[test]
    fn solve_cancellable_stops_on_preset_flag() {
        use std::sync::atomic::AtomicBool;
        let (m, rhs, _a) = tiny_system();
        let flag = AtomicBool::new(true);
        let err = crate::ops::solver::solve_cancellable(&m, &rhs, &flag).unwrap_err();
        assert!(matches!(err, PyrucastError::Interrupted));
    }

    #[test]
    fn solve_cancellable_completes_when_not_cancelled() {
        use std::sync::atomic::AtomicBool;
        let (m, rhs, a) = tiny_system();
        let flag = AtomicBool::new(false);
        let sol = crate::ops::solver::solve_cancellable(&m, &rhs, &flag).unwrap();
        // 2·T = 6 ⇒ T = 3.
        assert!((sol.value(a, "T").unwrap() - 3.0).abs() < 1e-12);
    }

    #[test]
    fn empty_matrix_yields_error() {
        let m = crate::containers::matrix::Matrix::empty();
        let coords = Handle::new(Coords::new(1).unwrap());
        let a = Node::create_in(coords.clone(), &[0.0]).unwrap();
        let mut sm = SubMesh::new(coords, ElementType::POI1);
        sm.add_cell(&[a.id()]).unwrap();
        let rhs = NodeField::from_sub(
            SubNodeField::from_poi1(&Handle::new(sm), vec!["q".into()]).unwrap(),
        );
        assert!(crate::ops::solver::solve(&m, &rhs).is_err());
    }

    #[test]
    fn factorization_cache_reused_then_invalidated_on_change() {
        use crate::containers::matrix::{DofOrdering, SubMatrix};
        let (mut m, rhs, a) = tiny_system();

        // Nothing cached before the first solve.
        assert!(m.cached_factorization::<Factorization>().is_none());

        // First solve factorizes + caches; 2·T = 6 ⇒ T = 3.
        let s1 = crate::ops::solver::solve(&m, &rhs).unwrap();
        assert!((s1.value(a, "T").unwrap() - 3.0).abs() < 1e-12);
        assert!(m.cached_factorization::<Factorization>().is_some());

        // Second solve reuses the cached factorization: identical result.
        let s2 = crate::ops::solver::solve(&m, &rhs).unwrap();
        assert_eq!(s1.value(a, "T").unwrap(), s2.value(a, "T").unwrap());

        // Mutating the matrix invalidates the cache.
        let coords = m.iter().next().unwrap().read().coords();
        let b = Node::create_in(coords.clone(), &[1.0]).unwrap();
        let sm = {
            let mut sm = SubMesh::new(coords, ElementType::POI1);
            sm.add_cell(&[b.id()]).unwrap();
            Handle::new(sm)
        };
        let mut block = SubMatrix::new(
            sm.clone(),
            sm.clone(),
            vec!["q".into()],
            vec!["T".into()],
            DofOrdering::NodesThenVars,
            Symmetry::None,
        )
        .unwrap();
        block.add_entry(b.id(), "q", b.id(), "T", 4.0).unwrap();
        m.add_sub(Handle::new(block)).unwrap();
        assert!(m.cached_factorization::<Factorization>().is_none());
    }

    /// A block that declares a sense and holds no row — an inequality on an
    /// empty support — leaves the solve on this path, its factorization reused.
    #[test]
    fn an_empty_inequality_block_keeps_the_factorization_cached() {
        use crate::containers::matrix::{DofOrdering, SubMatrix};
        use crate::models::{RelationSense, IMPOSED};
        let (mut m, rhs, _) = tiny_system();
        let coords = m.iter().next().unwrap().read().coords();
        let nothing = Handle::new(SubMesh::new(coords, ElementType::POI1));
        let mut block = SubMatrix::new(
            nothing.clone(),
            nothing,
            vec![IMPOSED.into()],
            vec!["T".into()],
            DofOrdering::NodesThenVars,
            Symmetry::None,
        )
        .unwrap();
        block.set_row_sense(RelationSense::GreaterEqual);
        m.add_sub(Handle::new(block)).unwrap();
        m.assemble().unwrap();

        crate::ops::solver::solve(&m, &rhs).unwrap();
        let first = m.cached_factorization::<Factorization>().unwrap();
        crate::ops::solver::solve(&m, &rhs).unwrap();
        let second = m.cached_factorization::<Factorization>().unwrap();
        assert!(Arc::ptr_eq(&first, &second));
    }

    /// The cache answers only the method it was made with: a Cholesky asked
    /// after an LU is attempted — and refuses this unsymmetric matrix —
    /// instead of being answered by the LU.
    #[test]
    fn a_cached_factorization_answers_only_its_own_method() {
        let (m, rhs, _) = tiny_system();
        crate::ops::solver::solve(&m, &rhs).unwrap();
        let cached = m.cached_factorization::<Factorization>().unwrap();
        assert_eq!(cached.method(), "lu");
        let cholesky = SolveOptions {
            method: SolveMethod::Cholesky,
            ..Default::default()
        };
        let err = crate::ops::solver::solve_with_options(&m, &rhs, &cholesky).unwrap_err();
        assert!(err.to_string().contains("symmetric"), "{err}");
    }

    #[test]
    fn solve_with_cache_disabled_does_not_populate() {
        let (m, rhs, a) = tiny_system();
        let opts = SolveOptions {
            method: SolveMethod::Lu,
            cache: false,
            ..Default::default()
        };
        let s = crate::ops::solver::solve_with_options(&m, &rhs, &opts).unwrap();
        assert!((s.value(a, "T").unwrap() - 3.0).abs() < 1e-12);
        assert!(m.cached_factorization::<Factorization>().is_none());
    }
}
