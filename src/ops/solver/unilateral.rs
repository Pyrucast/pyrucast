//! Unilateral (inequality) constraint solve by the **active-set** (status)
//! method — the path of [`super::solve`] for a matrix whose relation rows carry
//! a non-equality [`RelationSense`].
//!
//! A unilateral relation `Σₖ aₖ·u(nodeₖ,varₖ) ≥ g` (or `≤ g`) obeys the KKT
//! complementarity conditions instead of a plain equation: either the relation
//! is **active** (it holds as an equality and its multiplier `λ` carries the
//! reaction) or it is **inactive** (the gap `C·u − g` is on the feasible side
//! and `λ = 0`). Which relations are active is not known in advance; the status
//! method iterates on it:
//!
//! 1. start from a trial active set (every inequality active, or the previous
//!    converged status when cached — a *warm start*);
//! 2. solve the saddle-point system with each **inactive** relation taken out:
//!    its row and its multiplier's column emptied, `λ_r = 0` in their place
//!    (the matrix keeps its size, and its symmetry);
//! 3. check the signs: an active relation whose `λ` pulls (sign infeasible for
//!    its sense) is released; an inactive relation whose gap penetrates is
//!    activated;
//! 4. no status change ⇒ converged (the finite loop of the classical status
//!    method); otherwise refactorize and repeat.
//!
//! # Sign convention
//!
//! The assembled saddle-point reads `K·u + Cᵀ·λ = f`, `C·u = g` (see
//! [`Relations`](crate::models::relations::Relations)); against the KKT multiplier `μ ≥ 0`
//! of a `≥` constraint (`K·u − Cᵀ·μ = f`) this gives `λ = −μ`. Hence, in the
//! solution field (same convention as the Lagrange path):
//!
//! - `GreaterEqual` — an active relation has `λ ≤ 0`; released when `λ > tol`;
//! - `LessEqual` — an active relation has `λ ≥ 0`; released when `λ < −tol`.
//!
//! An inactive relation reports `λ = 0` exactly: nothing couples `λ_r` to the
//! rest of the system, so no round-off reaches it, and none passes from it to the
//! structure.
//!
//! # Input
//!
//! Everything is read from the matrix ([`relation_rows`]): an inequality is a
//! relation row whose block declares a sense, its coefficients are the row, its
//! multiplier the column of the same node. Equality relations are left untouched
//! (their rows are always enforced). [`super::solve`] only comes here when the
//! matrix carries an inequality.

use crate::atoms::NodeId;
use crate::containers::matrix::Matrix;
use crate::containers::node_field::NodeField;
use crate::error::{PyrucastError, Result};
use crate::interrupt::Cancel;
use crate::models::RelationSense;
use nalgebra::{DMatrix, DVector};
use nalgebra_sparse::CsrMatrix;
use parking_lot::Mutex;
use std::collections::HashMap;
use std::sync::Arc;

use super::lu::{self, factorize_csr, Factored, SolveMethod};
use super::relations::relation_rows;
use super::scaling::SystemScaling;
use super::singular::Unknowns;
use super::SolveOptions;

type NamedDof = (NodeId, String);

/// How the active-set loop factorizes each status's system.
///
/// Both variants explore the **same** status trajectory (identical KKT checks,
/// same converged result) — they differ only in how the linear system of a
/// status is factorized.
///
/// ```
/// # use pyrucast::models::symmetry::MaterialSymmetry;
/// # use pyrucast::aggregate::Aggregate;
/// # use pyrucast::atoms::{ElementType, Node};
/// # use pyrucast::containers::field::SubField;
/// # use pyrucast::containers::finite_element_space::FiniteElementSpace;
/// # use pyrucast::containers::mesh::{Mesh, SubMesh};
/// # use pyrucast::containers::node_field::NodeField;
/// # use pyrucast::coords::Coords;
/// # use pyrucast::handle::Handle;
/// # use pyrucast::models::RelationSense;
/// # use pyrucast::named::Named;
/// # use pyrucast::ops::{element_field, matrix, mesh, model, solver};
/// # use pyrucast::ops::solver::{ActiveSetMethod, SolveOptions};
/// # let coords = Handle::new(Coords::new(1).unwrap());
/// # let n: Vec<Node> = (0..3)
/// #     .map(|i| Node::create_in(coords.clone(), &[i as f64 / 2.0]).unwrap())
/// #     .collect();
/// # let mut sm = SubMesh::new(coords.clone(), ElementType::SEG2);
/// # for i in 0..2 { sm.add_cell(&[n[i].id(), n[i + 1].id()]).unwrap(); }
/// # let fes = FiniteElementSpace::lagrange1(&Mesh::from_submesh(sm)).unwrap();
/// # let impose = mesh::poi1_from_nodes(&n[..1]).unwrap();
/// # let barre = model::heat_conduction(&fes, MaterialSymmetry::Isotropic)?;
/// # let modele = barre.union(&model::dirichlet(&impose, &barre, "T", RelationSense::GreaterEqual)?)?;
/// # let materiaux = element_field::material_field(&modele, &[("k", 1.0)])?;
/// # let k = matrix::stiffness(&modele, &materiaux)?;
/// # let charge = NodeField::from_submesh(&modele.multiplier_mesh().get(0)?,
/// #                                      vec!["imposed".into()])?;
/// # charge.get(0)?.write().add_to_component("imposed", 100.0)?;
/// assert_eq!(ActiveSetMethod::parse("refactorize")?, ActiveSetMethod::Refactorize);
/// // Both variants walk the **same** status trajectory and converge to the
/// // same result; only the way of factorizing differs.
/// let lire = |active_set| -> f64 {
///     let o = SolveOptions { active_set, cache: false, ..Default::default() };
///     solver::solve_with_options(&k, &charge, &o).unwrap().value(n[2].id(), "T").unwrap()
/// };
/// assert!((lire(ActiveSetMethod::SchurComplement) - lire(ActiveSetMethod::Refactorize)).abs() < 1e-9);
/// # Ok::<(), pyrucast::PyrucastError>(())
/// ```
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ActiveSetMethod {
    /// Factorize the **inequality-free base** `A` (every unilateral relation
    /// released) **once**, cache it on the matrix, and obtain each status by a
    /// small dense system (the *Delassus* operator) — no sparse
    /// refactorization per status change. Falls back automatically to
    /// [`Refactorize`](Self::Refactorize) when `A` is singular (a structure that
    /// does not hold without contact, e.g. a body merely resting on a support).
    #[default]
    SchurComplement,
    /// Refactorize the full sparse saddle-point at each status change. The
    /// original method: robust to a singular base, but pays one sparse
    /// factorization per iteration.
    Refactorize,
}

impl crate::named::Named for ActiveSetMethod {
    const LABEL: &'static str = "active-set method";
    const VALUES: &'static [Self] = &[
        ActiveSetMethod::SchurComplement,
        ActiveSetMethod::Refactorize,
    ];

    fn name(self) -> &'static str {
        match self {
            ActiveSetMethod::SchurComplement => "schur",
            ActiveSetMethod::Refactorize => "refactorize",
        }
    }
}

/// One inequality relation, resolved against the numbering of the system the
/// loop runs on — the assembled saddle-point, or the system an elimination
/// reduced it to.
pub(super) struct Inequality {
    /// Row index of the relation.
    pub(super) row: usize,
    /// Column index of its multiplier.
    pub(super) lambda_col: usize,
    /// `(column, coefficient)` of every term — evaluates the gap `C·u − g`.
    pub(super) term_cols: Vec<(usize, f64)>,
    /// `(row, coefficient)` of every entry of the multiplier's column: what `λ`
    /// pushes on.
    pub(super) term_rows: Vec<(usize, f64)>,
    /// `GreaterEqual` or `LessEqual` (equalities are not collected).
    pub(super) sense: RelationSense,
    /// The factors the system scaled this relation by (see
    /// [`super::scaling`]): its multiplier column's and its row's, `1` when the
    /// system is unscaled. The sign tests read them to keep their tolerance in
    /// the original units — a reaction in newtons, a gap in metres.
    pub(super) lambda_scale: f64,
    pub(super) row_scale: f64,
}

/// The square system the loop runs on, every relation in place: CSR arrays,
/// borrowed.
#[derive(Clone, Copy)]
pub(super) struct System<'a> {
    pub(super) offsets: &'a [usize],
    pub(super) cols: &'a [usize],
    pub(super) vals: &'a [f64],
    /// Whether the array is symmetric (see [`factorize_csr`]). Every status's
    /// system is then symmetric too.
    pub(super) symmetric: bool,
    /// The names of its columns.
    pub(super) unknowns: Unknowns<'a>,
}

/// The Schur/Delassus artifacts cached across solves (matrix-invariant): the
/// factors of the inequality-free base `A` and, built lazily, the column each
/// active relation corrects the solution by.
struct SchurCache {
    /// The factors of the base `A` (all unilateral relations released).
    base: Arc<Factored>,
    /// `zᵣ` (see [`schur_column`]), keyed by the inequality's constraint-row
    /// index; filled on first use of relation `r` and reused by later solves.
    columns: HashMap<usize, Arc<Vec<f64>>>,
    /// Last converged status, reused as the Schur path's warm start.
    warm: Option<Vec<bool>>,
    /// Whether the system of `warm` was found regular
    /// ([`SolveOptions::check_singular`]).
    checked: bool,
}

/// The Schur base's lifecycle on a given matrix: not yet attempted, established
/// singular (⇒ the Schur path permanently falls back), or ready with its cache.
enum SchurSlot {
    Untried,
    Singular,
    Ready(SchurCache),
}

/// A converged status and its factorized system.
#[derive(Clone)]
struct Converged {
    /// `true` = active, one per inequality.
    status: Vec<bool>,
    factored: Arc<Factored>,
    /// Whether the system was found regular ([`SolveOptions::check_singular`]).
    checked: bool,
}

/// The active-set loop over one system: its inequalities and, per method, the
/// warm start and the cached factors. Kept with whatever is cached on the
/// matrix — the Lagrange state below, or the elimination's condensation — so
/// that a re-solve warm-starts.
pub(super) struct ActiveSet {
    /// The resolved inequality relations, in row order (deterministic).
    inequalities: Vec<Inequality>,
    /// How its systems are factorized: the cached factors serve no other method.
    pub(super) method: SolveMethod,
    /// [`Refactorize`](ActiveSetMethod::Refactorize) warm start: last converged
    /// status and the factors of its system.
    last: Mutex<Option<Converged>>,
    /// [`SchurComplement`](ActiveSetMethod::SchurComplement) base + columns cache.
    schur: Mutex<SchurSlot>,
}

impl ActiveSet {
    /// The loop over the `inequalities`, factorizing by `method`, nothing cached
    /// yet.
    pub(super) fn new(inequalities: Vec<Inequality>, method: SolveMethod) -> Self {
        Self {
            inequalities,
            method,
            last: Mutex::new(None),
            schur: Mutex::new(SchurSlot::Untried),
        }
    }

    /// Run the loop on `system` with the right-hand side `b_full` (the
    /// imposed values at the relation rows): the solution, in the system's
    /// column numbering, inactive relations reporting a zero multiplier.
    pub(super) fn run(
        &self,
        system: System,
        b_full: &[f64],
        options: &SolveOptions,
        cancel: &dyn Cancel,
    ) -> Result<Vec<f64>> {
        // The Schur path reuses one base factorization; it falls back to the
        // refactorizing path (Ok(None)) when the base is singular.
        if options.active_set == ActiveSetMethod::SchurComplement
            && let Some(x) = solve_schur(self, system, b_full, options, cancel)?
        {
            return Ok(x);
        }
        solve_refactorize(self, system, b_full, options, cancel)
    }
}

/// The active-set state of the Lagrange path, cached transparently on the
/// [`Matrix`] (cleared on any matrix mutation): the row layout the right-hand
/// side is gathered on, and the loop.
struct ActiveSetState {
    /// The matrix row layout (gathers the rhs; the solution is wrapped by
    /// [`Matrix::field_from_col_values`], which reads the column layout from
    /// the assembled matrix itself).
    row_dofs: Vec<NamedDof>,
    /// The loop over the matrix's inequality relations — their coefficients
    /// already scaled when `scaling` is set.
    set: ActiveSet,
    /// The unknowns balanced and the relations brought to their scale (see
    /// [`super::scaling`]); `None` when nothing is scaled.
    scaling: Option<SystemScaling>,
}

/// The active-set path of [`super::solve`], for a matrix that carries
/// inequality relations.
pub(super) fn solve(
    matrix: &Matrix,
    rhs: &NodeField,
    options: &SolveOptions,
    cancel: &dyn Cancel,
) -> Result<NodeField> {
    cancel.check()?;

    // ── Step 1 — obtain the active-set state (cached or fresh) ─────────
    let state: Arc<ActiveSetState> = if options.cache {
        match matrix.cached_factorization::<ActiveSetState>() {
            Some(s) if s.set.method == options.method => s,
            _ => {
                let s = Arc::new(build_state(matrix, options.method)?);
                matrix.store_factorization(s.clone());
                s
            }
        }
    } else {
        Arc::new(build_state(matrix, options.method)?)
    };

    // A block declared a sense on rows it does not hold: nothing to decide.
    if state.set.inequalities.is_empty() {
        return lu::solve(matrix, rhs, options, cancel);
    }
    cancel.check()?;

    // ── Step 2 — full rhs (g at the constraint rows) + the assembled CSR,
    //    borrowed; both balanced when the system is scaled ──────────────
    let mut b_full = rhs.gather(&state.row_dofs);
    let (offsets, cols, vals) = matrix.csr_arrays()?;
    let scaled = state.scaling.as_ref().map(|scale| {
        scale.scale_rhs(&mut b_full);
        scale.scale_csr(offsets, cols, vals)
    });
    let system = System {
        offsets,
        cols,
        vals: scaled.as_deref().unwrap_or(vals),
        symmetric: matrix.symmetric()
            && state
                .scaling
                .as_ref()
                .is_none_or(SystemScaling::is_symmetric),
        unknowns: Unknowns {
            vars: &matrix.dof_vars(),
            keys: &matrix.col_dof_keys()?,
        },
    };

    // ── Step 3 — the loop; the solution wrapped on the blocks' own column
    //    supports (`x` is in the assembled column order) ────────────────
    let mut x = state.set.run(system, &b_full, options, cancel)?;
    if let Some(scale) = &state.scaling {
        scale.unscale_solution(&mut x);
    }
    matrix.field_from_col_values(&x)
}

/// The KKT sign test on one status's solution `x`: release every active relation
/// whose multiplier `λ` would make its reaction `−λ` pull, activate every
/// inactive one whose gap penetrates.
/// Returns whether the status changed. Shared by both active-set methods.
fn update_status(
    inequalities: &[Inequality],
    status: &mut [bool],
    x: &[f64],
    b_full: &[f64],
    tol: f64,
) -> bool {
    let mut changed = false;
    for (ineq, active) in inequalities.iter().zip(status.iter_mut()) {
        if *active {
            // Active: the reaction −λ must not pull. λ = −μ (see module doc). On a
            // scaled system `x` holds λ / lambda_scale: the tolerance follows.
            let lambda = x[ineq.lambda_col];
            let tol_lambda = tol / ineq.lambda_scale;
            let release = match ineq.sense {
                RelationSense::GreaterEqual => lambda > tol_lambda,
                RelationSense::LessEqual => lambda < -tol_lambda,
                RelationSense::Equality => unreachable!("equalities are not collected"),
            };
            if release {
                *active = false;
                changed = true;
            }
        } else {
            // Inactive: the gap C·u − g must stay on the feasible side.
            // On a scaled system the row, hence the gap, carries row_scale.
            let cu: f64 = ineq.term_cols.iter().map(|&(c, a)| a * x[c]).sum();
            let gap = cu - b_full[ineq.row];
            let tol_gap = tol * ineq.row_scale;
            let violated = match ineq.sense {
                RelationSense::GreaterEqual => gap < -tol_gap,
                RelationSense::LessEqual => gap > tol_gap,
                RelationSense::Equality => unreachable!("equalities are not collected"),
            };
            if violated {
                *active = true;
                changed = true;
            }
        }
    }
    changed
}

/// The original method: refactorize the full sparse saddle-point at each status
/// change, warm-started from the cached converged status + its factors.
fn solve_refactorize(
    state: &ActiveSet,
    system: System,
    b_full: &[f64],
    options: &SolveOptions,
    cancel: &dyn Cancel,
) -> Result<Vec<f64>> {
    // Initial status: warm start (status + its factorization) or all-active.
    let (mut status, mut current) = match state.last.lock().clone() {
        Some(last) => (last.status, Some((last.factored, last.checked))),
        None => (vec![true; state.inequalities.len()], None),
    };

    for _iter in 0..options.max_iter {
        cancel.check()?;

        // Factorize the current status's system (reused when warm-started).
        let (factored, checked) = match current.take() {
            Some(reused) => reused,
            None => {
                let a = status_system(system, &state.inequalities, &status);
                (Arc::new(factorize_status(&a, system, options)?), false)
            }
        };

        // Solve with g zeroed at the inactive constraint rows (λ_r = 0).
        let mut b = b_full.to_vec();
        for (ineq, &active) in state.inequalities.iter().zip(&status) {
            if !active {
                b[ineq.row] = 0.0;
            }
        }
        let x = factored.solve_vec(&b);
        if x.iter().any(|v| !v.is_finite()) {
            return Err(PyrucastError::Message(format!(
                "solve: {} failed (matrix is singular — check that the \
                 structure is supported when every unilateral relation releases)",
                factored.method()
            )));
        }
        cancel.check()?;

        if !update_status(&state.inequalities, &mut status, &x, b_full, options.tol) {
            if options.check_singular && !checked {
                let a = status_system(system, &state.inequalities, &status);
                factored.check(&a, system.symmetric, &system.unknowns)?;
            }
            // Converged: remember the status + factors for the next warm start.
            if options.cache {
                *state.last.lock() = Some(Converged {
                    status,
                    factored,
                    checked: checked || options.check_singular,
                });
            }
            return Ok(x);
        }
    }

    Err(PyrucastError::Message(format!(
        "solve: the active set did not converge in {} iterations \
         (cycling — try a looser tol, or check the model)",
        options.max_iter
    )))
}

/// The Schur/Delassus method: factorize the inequality-free base `A` once, then
/// obtain each status by a small dense system, reusing `A`'s factors and the
/// cached column of each relation.
///
/// Returns `Ok(None)` (asking the caller to fall back to
/// [`solve_refactorize`]) when the base is singular or any base solve goes
/// non-finite; `Ok(Some(x))` on a converged solution.
///
/// [`SolveOptions::check_singular`] factorizes the converged status, unless it is
/// the cached one, already checked: a regular base says nothing of the relations
/// that became active, one of which may repeat another. Their multipliers are
/// back in it: it takes an `L·D·Lᵀ` where the base took a Cholesky.
fn solve_schur(
    state: &ActiveSet,
    system: System,
    b_full: &[f64],
    options: &SolveOptions,
    cancel: &dyn Cancel,
) -> Result<Option<Vec<f64>>> {
    // ── Base `A` (all relations released), factorized once and cached ──
    let mut slot = state.schur.lock();
    match &*slot {
        SchurSlot::Singular => return Ok(None),
        SchurSlot::Ready(_) => {}
        SchurSlot::Untried => {
            let all_inactive = vec![false; state.inequalities.len()];
            // A singular base is a legitimate outcome (the structure needs
            // contact to hold): mark it and let the caller refactorize. faer
            // may factor a singular matrix into *finite* garbage without
            // erroring, so a round-trip solve confirms non-singularity.
            let a = status_system(system, &state.inequalities, &all_inactive);
            match factorize_status(&a, system, options) {
                Ok(base) if is_nonsingular(&base, &a) => {
                    *slot = SchurSlot::Ready(SchurCache {
                        base: Arc::new(base),
                        columns: HashMap::new(),
                        warm: None,
                        checked: false,
                    });
                }
                _ => {
                    *slot = SchurSlot::Singular;
                    return Ok(None);
                }
            }
        }
    }
    let cache = match &mut *slot {
        SchurSlot::Ready(c) => c,
        _ => unreachable!("base just established Ready"),
    };
    let base = cache.base.clone();

    // Warm start from the last converged status (else all-active).
    let mut status = cache
        .warm
        .clone()
        .unwrap_or_else(|| vec![true; state.inequalities.len()]);

    for _iter in 0..options.max_iter {
        cancel.check()?;

        let Some(x) = schur_status_solve(
            &base,
            &mut cache.columns,
            &state.inequalities,
            &status,
            b_full,
        ) else {
            // A non-finite solve ⇒ fall back to refactorization.
            return Ok(None);
        };
        cancel.check()?;

        if !update_status(&state.inequalities, &mut status, &x, b_full, options.tol) {
            let checked = cache.checked && cache.warm.as_ref() == Some(&status);
            if options.check_singular && !checked {
                let a = status_system(system, &state.inequalities, &status);
                let method = match options.method {
                    SolveMethod::Cholesky => SolveMethod::Ldlt,
                    method => method,
                };
                let factored = factorize_status(&a, system, &SolveOptions { method, ..*options })?;
                factored.check(&a, system.symmetric, &system.unknowns)?;
            }
            if options.cache {
                cache.warm = Some(status);
                cache.checked = checked || options.check_singular;
            }
            return Ok(Some(x));
        }
    }

    Err(PyrucastError::Message(format!(
        "solve: the active set did not converge in {} iterations \
         (cycling — try a looser tol, or check the model)",
        options.max_iter
    )))
}

/// Whether `a` is non-singular, by a round-trip solve: `A⁻¹·(A·1)` must recover
/// `1`. A rigid mode (the structure floats without contact) makes it singular;
/// faer then returns a solution off by a large multiple of the null vector,
/// which this catches (finite garbage included).
fn is_nonsingular(factored: &Factored, a: &CsrMatrix<f64>) -> bool {
    let b: Vec<f64> = a.row_iter().map(|row| row.values().iter().sum()).collect();
    // A NaN compares false: it is caught too.
    factored
        .solve_vec(&b)
        .iter()
        .all(|&v| (v - 1.0).abs() < 1e-6)
}

/// The column `zᵣ = A⁻¹·Cᵀᵣ − e_λ(r)` that a unit multiplier `λᵣ` takes off the
/// solution of the base `A`, computed on first use. `Cᵀᵣ` is the multiplier's
/// column, and `−1` at its own place gives `λᵣ` its value in the solution.
fn schur_column(
    base: &Factored,
    columns: &mut HashMap<usize, Arc<Vec<f64>>>,
    ineq: &Inequality,
    n: usize,
) -> Arc<Vec<f64>> {
    if let Some(z) = columns.get(&ineq.row) {
        return z.clone();
    }
    let mut z = vec![0.0; n];
    for &(row, a) in &ineq.term_rows {
        z[row] = a;
    }
    base.solve_in_place(&mut z);
    z[ineq.lambda_col] = -1.0;
    let z = Arc::new(z);
    columns.insert(ineq.row, z.clone());
    z
}

/// Solve one status's saddle-point system from the released base `A`, where
/// every inequality is taken out. The multipliers `λ` of the active ones push
/// the solution of `A` until each of their relations holds:
///
/// ```text
/// y₀ = A⁻¹·b        x = y₀ − Z·λ        C·x = g   ⇒   (C·Z)·λ = C·y₀ − g
/// ```
///
/// with `b` zero at the relation rows and `Z = [zᵣ]` the cached columns
/// ([`schur_column`]). The `k×k` system (`C·Z` — the active Delassus operator)
/// is dense.
///
/// Returns `None` when a solve is non-finite (⇒ the caller falls back).
fn schur_status_solve(
    base: &Factored,
    columns: &mut HashMap<usize, Arc<Vec<f64>>>,
    inequalities: &[Inequality],
    status: &[bool],
    b_full: &[f64],
) -> Option<Vec<f64>> {
    let mut x = b_full.to_vec();
    for ineq in inequalities {
        x[ineq.row] = 0.0;
    }
    base.solve_in_place(&mut x);
    if x.iter().any(|v| !v.is_finite()) {
        return None;
    }

    let active: Vec<&Inequality> = std::iter::zip(inequalities, status)
        .filter_map(|(ineq, &active)| active.then_some(ineq))
        .collect();
    if active.is_empty() {
        return Some(x);
    }
    let zs: Vec<Arc<Vec<f64>>> = active
        .iter()
        .map(|ineq| schur_column(base, columns, ineq, x.len()))
        .collect();
    if zs.iter().any(|z| z.iter().any(|v| !v.is_finite())) {
        return None;
    }

    let k = active.len();
    let row_dot = |ineq: &Inequality, v: &[f64]| -> f64 {
        ineq.term_cols.iter().map(|&(c, a)| a * v[c]).sum()
    };
    let delassus = DMatrix::from_fn(k, k, |i, j| row_dot(active[i], &zs[j]));
    let excess = DVector::from_fn(k, |i, _| row_dot(active[i], &x) - b_full[active[i].row]);
    let lambda = delassus.lu().solve(&excess)?;
    if lambda.iter().any(|v| !v.is_finite()) {
        return None;
    }
    for (z, &l) in std::iter::zip(&zs, &lambda) {
        for (xi, &zi) in std::iter::zip(&mut x, z.iter()) {
            *xi -= l * zi;
        }
    }
    Some(x)
}

/// The inequality relations of the matrix, resolved against its DOF layout.
/// Equality relations are skipped (their rows are always enforced as-is).
fn build_state(matrix: &Matrix, method: SolveMethod) -> Result<ActiveSetState> {
    let row_dofs = matrix.row_dofs()?;
    let n_cols = matrix.col_dof_keys()?.len();
    if row_dofs.len() != n_cols {
        return Err(PyrucastError::Message(format!(
            "solve: matrix must be square; got {}×{}",
            row_dofs.len(),
            n_cols
        )));
    }
    let vars = matrix.dof_vars();
    let (row_keys, col_keys) = matrix.dof_key_orders()?;
    let (offsets, cols, vals) = matrix.csr_arrays()?;
    let scaling = SystemScaling::of(&vars, &row_keys, &col_keys, offsets, cols, vals);
    // The coefficients of a relation follow the system they are read against:
    // scaled with it, each test keeping its two factors.
    let row_of = |r: usize| scaling.as_ref().map_or(1.0, |s| s.row(r));
    let col_of = |c: usize| scaling.as_ref().map_or(1.0, |s| s.col(c));
    let mut inequalities: Vec<Inequality> = relation_rows(matrix)?
        .into_iter()
        .filter(|r| r.sense != RelationSense::Equality)
        .map(|r| {
            let row_scale = row_of(r.row);
            let term_cols: Vec<(usize, f64)> = r
                .terms
                .into_iter()
                .map(|(c, a)| (c, row_scale * a * col_of(c)))
                .collect();
            Inequality {
                row: r.row,
                lambda_col: r.lambda_col,
                term_cols,
                term_rows: Vec::new(),
                sense: r.sense,
                lambda_scale: col_of(r.lambda_col),
                row_scale,
            }
        })
        .collect();
    // The multipliers' columns, without their entries on the inequality rows, in
    // one pass over the rows.
    let mut of_col = vec![None; n_cols];
    let mut is_inequality = vec![false; row_dofs.len()];
    for (i, ineq) in inequalities.iter().enumerate() {
        of_col[ineq.lambda_col] = Some(i);
        is_inequality[ineq.row] = true;
    }
    for row in (0..row_dofs.len()).filter(|&row| !is_inequality[row]) {
        for k in offsets[row]..offsets[row + 1] {
            if let Some(i) = of_col[cols[k]] {
                let a = row_of(row) * vals[k] * col_of(cols[k]);
                inequalities[i].term_rows.push((row, a));
            }
        }
    }
    Ok(ActiveSetState {
        row_dofs,
        set: ActiveSet::new(inequalities, method),
        scaling,
    })
}

/// Test-only counter of sparse saddle-point factorizations, used to assert that
/// the Schur path factorizes the base **once** where the refactorizing path pays
/// one per status iteration.
#[cfg(test)]
pub(crate) static FACTORIZE_CALLS: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

/// The system of one status: `system` with every **inactive** inequality taken
/// out, its row and its multiplier's column emptied and `λ_r = 0` put in their
/// place. An inactive `λ_r` is zero, so its column carried nothing: the solution
/// is the same, and a symmetric system stays symmetric.
fn status_system(system: System, inequalities: &[Inequality], status: &[bool]) -> CsrMatrix<f64> {
    let n = system.offsets.len() - 1;
    // For each row taken out, the column where its `1` goes.
    let mut unit_at = vec![None; n];
    let mut emptied_col = vec![false; n];
    for (ineq, _) in std::iter::zip(inequalities, status).filter(|&(_, &active)| !active) {
        unit_at[ineq.row] = Some(ineq.lambda_col);
        emptied_col[ineq.lambda_col] = true;
    }
    let mut offsets = Vec::with_capacity(n + 1);
    let mut cols = Vec::with_capacity(system.cols.len());
    let mut vals = Vec::with_capacity(system.vals.len());
    offsets.push(0);
    for (row, unit) in unit_at.iter().enumerate() {
        match *unit {
            Some(col) => {
                cols.push(col);
                vals.push(1.0);
            }
            None => {
                for k in system.offsets[row]..system.offsets[row + 1] {
                    if !emptied_col[system.cols[k]] {
                        cols.push(system.cols[k]);
                        vals.push(system.vals[k]);
                    }
                }
            }
        }
        offsets.push(cols.len());
    }
    CsrMatrix::try_from_csr_data(n, n, offsets, cols, vals)
        .expect("rows of a CSR, some entries left out")
}

/// Factorize `a`, the system of one status of `system`, by the method `options`
/// names. [`SolveOptions::check_singular`] waits for the final status.
fn factorize_status(
    a: &CsrMatrix<f64>,
    system: System,
    options: &SolveOptions,
) -> Result<Factored> {
    #[cfg(test)]
    FACTORIZE_CALLS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let (offsets, cols, vals) = a.csr_data();
    factorize_csr(
        a.nrows(),
        offsets,
        cols,
        vals,
        system.symmetric,
        &system.unknowns,
        &SolveOptions {
            check_singular: false,
            ..*options
        },
    )
}

// ─── Unit tests ────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use crate::aggregate::Aggregate;
    use crate::atoms::{ElementType, Node};
    use crate::containers::element_field::{ElementField, SubElementField};
    use crate::containers::field::SubField;
    use crate::containers::finite_element_space::FiniteElementSpace;
    use crate::containers::matrix::{dof_key, Matrix};
    use crate::containers::mesh::{Mesh, SubMesh};
    use crate::containers::model::{Model, SubModel};
    use crate::containers::node_field::SubNodeField;
    use crate::coords::Coords;
    use crate::handle::Handle;
    use crate::interrupt::NoCancel;
    use crate::models::symmetry::MaterialSymmetry;
    use crate::models::MULTIPLIER;
    use crate::ops::matrix::stiffness;
    use crate::ops::solver::RelationMethod;

    use std::sync::atomic::Ordering;

    /// A 2-element heat bar on `[0, 1]` (`k = 1`) with `T(0) = 0` (equality) and
    /// **two loose lower bounds** `T(x₁) ≥ −10`, `T(x₂) ≥ −20`, driven by a
    /// positive flux `q` at the right end. The unconstrained solution `T = q·x`
    /// is positive, so **both bounds release** — a two-status-iteration problem
    /// starting from the all-active warm start.
    fn two_loose_bounds(q: f64) -> (Matrix, NodeField, Vec<Node>) {
        let coords = Handle::new(Coords::new(1).unwrap());
        let nodes: Vec<Node> = (0..=2)
            .map(|i| Node::create_in(coords.clone(), &[i as f64 * 0.5]).unwrap())
            .collect();
        let mut mesh = Mesh::from_submesh(SubMesh::new(coords.clone(), ElementType::SEG2));
        mesh.add_cell(&[nodes[0].id(), nodes[1].id()]).unwrap();
        mesh.add_cell(&[nodes[1].id(), nodes[2].id()]).unwrap();
        let fes = FiniteElementSpace::lagrange1(&mesh).unwrap();
        let sub = fes.get(0).unwrap();

        let mut mat = SubElementField::new(sub.clone(), vec!["k".into()]).unwrap();
        mat.set_uniform("k", 1.0).unwrap();
        let mut materials = ElementField::empty();
        materials.add_sub(Handle::new(mat)).unwrap();

        let mut model = Model::empty();
        model
            .add_sub(Handle::new(
                SubModel::heat_conduction(sub, MaterialSymmetry::Isotropic).unwrap(),
            ))
            .unwrap();

        let poi1 = |n: &Node| {
            Mesh::from_submesh(SubMesh::poi1_from_nodes(std::slice::from_ref(n)).unwrap())
        };

        // Equality T(0) = 0.
        let imp0 = poi1(&nodes[0]);
        let dir = SubModel::dirichlet(&imp0, &model, "T", Default::default()).unwrap();
        let dir_mult = dir.multiplier_nodes()[0];
        model.add_sub(Handle::new(dir)).unwrap();

        // Two loose lower bounds at nodes 1 and 2.
        let mut bound_mults = Vec::new();
        for node in [&nodes[1], &nodes[2]] {
            let imp = poi1(node);
            let b = SubModel::dirichlet(&imp, &model, "T", RelationSense::GreaterEqual).unwrap();
            bound_mults.push(b.multiplier_nodes()[0]);
            model.add_sub(Handle::new(b)).unwrap();
        }

        // rhs: flux q at the right node, imposed values at every multiplier slot.
        let mut rhs_sm = SubMesh::new(coords, ElementType::POI1);
        rhs_sm.add_cell(&[nodes[2].id()]).unwrap();
        rhs_sm.add_cell(&[dir_mult]).unwrap();
        rhs_sm.add_cell(&[bound_mults[0]]).unwrap();
        rhs_sm.add_cell(&[bound_mults[1]]).unwrap();
        let rhs_sm = Handle::new(rhs_sm);
        let mut rhs = SubNodeField::from_poi1(&rhs_sm, vec!["q".into(), "imposed".into()]).unwrap();
        rhs.set_value(nodes[2].id(), "q", q).unwrap();
        rhs.set_value(dir_mult, "imposed", 0.0).unwrap();
        rhs.set_value(bound_mults[0], "imposed", -10.0).unwrap();
        rhs.set_value(bound_mults[1], "imposed", -20.0).unwrap();
        let rhs = NodeField::from_sub(rhs);

        let k = stiffness(&model, &materials).unwrap();
        (k, rhs, nodes)
    }

    fn opts(active_set: ActiveSetMethod) -> SolveOptions {
        SolveOptions {
            active_set,
            ..Default::default()
        }
    }

    /// Serialize the tests that read the process-global [`FACTORIZE_CALLS`]
    /// counter (the default test harness runs them on parallel threads).
    static COUNT_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    /// The Schur path factorizes the base **once**, where the refactorizing path
    /// pays one sparse factorization per status iteration (here two: all-active,
    /// then all-inactive). Both reach the same solution.
    #[test]
    fn schur_factorizes_the_base_once() {
        let _guard = COUNT_LOCK.lock().unwrap();
        // Refactorize: fresh matrix, count the factorizations (all-active +
        // all-inactive = 2).
        let (k_ref, rhs, nodes) = two_loose_bounds(5.0);
        FACTORIZE_CALLS.store(0, Ordering::Relaxed);
        let sol_ref = crate::ops::solver::solve_with_options(
            &k_ref,
            &rhs,
            &opts(ActiveSetMethod::Refactorize),
        )
        .unwrap();
        let n_ref = FACTORIZE_CALLS.load(Ordering::Relaxed);
        assert!(
            n_ref >= 2,
            "refactorize pays one factorization per iteration, got {n_ref}"
        );

        // Schur: fresh matrix, only the base is factorized (1 call).
        let (k_schur, rhs_s, _n2) = two_loose_bounds(5.0);
        FACTORIZE_CALLS.store(0, Ordering::Relaxed);
        let sol_schur = crate::ops::solver::solve_with_options(
            &k_schur,
            &rhs_s,
            &opts(ActiveSetMethod::SchurComplement),
        )
        .unwrap();
        let n_schur = FACTORIZE_CALLS.load(Ordering::Relaxed);
        assert_eq!(n_schur, 1, "schur factorizes only the inequality-free base");

        // Both agree with the analytical T = 5·x (both bounds released).
        for (i, node) in nodes.iter().enumerate() {
            let expected = 5.0 * i as f64 * 0.5;
            let a = sol_ref.value(node.id(), "T").unwrap();
            let b = sol_schur.value(node.id(), "T").unwrap();
            assert!((a - expected).abs() < 1e-10);
            assert!((a - b).abs() < 1e-12, "schur and refactorize must agree");
        }
    }

    /// A re-solve on the same matrix reuses the cached base — **zero**
    /// factorization the second time — and warm-starts to the same solution.
    #[test]
    fn schur_resolve_reuses_the_cached_base() {
        let _guard = COUNT_LOCK.lock().unwrap();
        let (k, rhs, nodes) = two_loose_bounds(5.0);
        FACTORIZE_CALLS.store(0, Ordering::Relaxed);
        let first = crate::ops::solver::solve_with_options(
            &k,
            &rhs,
            &opts(ActiveSetMethod::SchurComplement),
        )
        .unwrap();
        assert_eq!(FACTORIZE_CALLS.load(Ordering::Relaxed), 1);

        // Second solve: base cached on the matrix, nothing refactorized.
        let again = crate::ops::solver::solve_with_options(
            &k,
            &rhs,
            &opts(ActiveSetMethod::SchurComplement),
        )
        .unwrap();
        assert_eq!(
            FACTORIZE_CALLS.load(Ordering::Relaxed),
            1,
            "the cached base must be reused (no new factorization)"
        );
        for node in &nodes {
            assert_eq!(
                first.value(node.id(), "T").unwrap(),
                again.value(node.id(), "T").unwrap()
            );
        }
    }

    /// The cached factors serve only the method they were made with: asked for
    /// another, the loop factorizes again. So does the elimination, whose cache
    /// holds the loop.
    #[test]
    fn the_cached_base_answers_only_its_own_method() {
        let _guard = COUNT_LOCK.lock().unwrap();
        for relations in [RelationMethod::Lagrange, RelationMethod::Eliminate] {
            let (k, rhs, _) = two_loose_bounds(5.0);
            FACTORIZE_CALLS.store(0, Ordering::Relaxed);
            let calls = [SolveMethod::Lu, SolveMethod::Ldlt, SolveMethod::Ldlt].map(|method| {
                let options = SolveOptions {
                    method,
                    relations,
                    ..Default::default()
                };
                crate::ops::solver::solve_with_options(&k, &rhs, &options).unwrap();
                FACTORIZE_CALLS.load(Ordering::Relaxed)
            });
            assert_eq!(calls, [1, 2, 2], "{relations:?}");
        }
    }

    /// Two unknowns of unit stiffness and two bounds that are identical to rounding,
    /// `u₀ ≤ 0` and `u₀ + 2⁻²⁶·u₁ ≤ 0`. Every number is exact: the loop converges
    /// with both held, on a base that is regular, and reports nothing unless the
    /// check is asked for.
    #[test]
    fn check_singular_refuses_two_identical_active_bounds() {
        let small = 2.0_f64.powi(-26);
        let system = System {
            offsets: &[0, 3, 5, 6, 8],
            cols: &[0, 2, 3, 1, 3, 0, 0, 1],
            vals: &[1.0, 1.0, 1.0, 1.0, small, 1.0, 1.0, small],
            symmetric: true,
            unknowns: Unknowns {
                vars: &["u".into(), MULTIPLIER.into()],
                keys: &[(0, 0), (1, 0), (2, 1), (3, 1)]
                    .map(|(node, var)| dof_key(NodeId(node), var)),
            },
        };
        let run = |check_singular| {
            let bounds = [(2, vec![(0, 1.0)]), (3, vec![(0, 1.0), (1, small)])];
            let inequalities = bounds.map(|(row, terms)| Inequality {
                row,
                lambda_col: row,
                term_rows: terms.clone(),
                term_cols: terms,
                sense: RelationSense::LessEqual,
                lambda_scale: 1.0,
                row_scale: 1.0,
            });
            let options = SolveOptions {
                check_singular,
                ..opts(ActiveSetMethod::SchurComplement)
            };
            ActiveSet::new(inequalities.into(), options.method).run(
                system,
                &[2.0, 0.0, 0.0, 0.0],
                &options,
                &NoCancel,
            )
        };
        assert_eq!(run(false).unwrap(), [0.0, 0.0, 2.0, 0.0]);
        let refusal = run(true).unwrap_err().to_string();
        assert!(refusal.contains("singular to rounding"), "{refusal}");
    }

    /// A chain of springs pulling more one way than the other, clamped at one
    /// end, pushed against two stops of which it reaches the last: a system the
    /// `L·D·Mᵀ` takes at every status, by both strategies, and that the check of
    /// the final one finds regular.
    #[test]
    fn a_non_symmetric_system_is_resolved_by_ldmt() {
        let _guard = COUNT_LOCK.lock().unwrap();
        let (n, clamp, stops) = (9, 6, [(7, 2), (8, 5)]);
        let mut a = nalgebra::DMatrix::zeros(n, n);
        for i in 0..5 {
            a[(i, i)] += 1.3;
            a[(i, i + 1)] -= 1.3;
            a[(i + 1, i + 1)] += 0.7;
            a[(i + 1, i)] -= 0.7;
        }
        for (row, unknown) in [(clamp, 0), stops[0], stops[1]] {
            a[(row, unknown)] = 1.0;
            a[(unknown, row)] = 1.0;
        }
        let csr = CsrMatrix::from(&a);
        let (offsets, cols, vals) = csr.csr_data();
        let keys: Vec<_> = (0..)
            .take(n)
            .map(|j| dof_key(NodeId(j), u32::from(j >= 6)))
            .collect();
        let system = System {
            offsets,
            cols,
            vals,
            symmetric: false,
            unknowns: Unknowns {
                vars: &["u".to_string(), MULTIPLIER.to_string()],
                keys: &keys,
            },
        };
        // Pushed by 1 at the end; the stops stand at 100 and at 0.5.
        let b = [0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 100.0, 0.5];
        for active_set in [
            ActiveSetMethod::SchurComplement,
            ActiveSetMethod::Refactorize,
        ] {
            let inequalities = stops.map(|(row, unknown)| Inequality {
                row,
                lambda_col: row,
                term_cols: vec![(unknown, 1.0)],
                term_rows: vec![(unknown, 1.0)],
                sense: RelationSense::LessEqual,
                lambda_scale: 1.0,
                row_scale: 1.0,
            });
            let set = ActiveSet::new(inequalities.into(), SolveMethod::Ldmt);
            let options = SolveOptions {
                method: SolveMethod::Ldmt,
                check_singular: true,
                ..opts(active_set)
            };
            let x = set
                .run(system, &b, &options, &crate::interrupt::NoCancel)
                .unwrap();
            assert_eq!(x[7], 0.0, "the far stop pushes nothing");
            assert!(x[8] > 0.1, "the near stop holds: {}", x[8]);
            assert!((x[5] - 0.5).abs() < 1e-14);
            // Every row but that of the stop out of reach.
            let gap = &a * nalgebra::DVector::from_column_slice(&x)
                - nalgebra::DVector::from_column_slice(&b);
            for (row, g) in gap.iter().enumerate().filter(|&(row, _)| row != 7) {
                assert!(g.abs() < 1e-13, "row {row}: {g:e}");
            }
        }
    }
}
