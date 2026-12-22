//! Telling a singular matrix from an ill-conditioned one, on its factors — the
//! check [`SolveOptions::check_singular`](super::SolveOptions::check_singular)
//! asks for.
//!
//! A structure nothing holds has a singular stiffness, but rounding leaves its
//! last pivot at some 1e-16 of the others instead of zero: the factorization
//! goes through and the solution is finite, enormous and wrong. The size of a
//! pivot does not settle it: a slender clamped beam has smaller ones than a
//! hinged beam that turns freely.
//!
//! What does is the reciprocal condition number `1 / (‖A‖₁ ‖A⁻¹‖₁)`, taken on
//! the matrix brought to a unit diagonal, and its relations to unit
//! coefficients, so that the units of the unknowns do not enter it. `‖A⁻¹‖₁` is estimated by Hager's method: starting from a
//! uniform vector `x`, solve `A y = x`, then `Aᵀ w = sign(y)`, whose largest
//! component names the column of `A⁻¹` to try next. It takes a few solves, and
//! no factorization. Below the machine precision, no digit of the solution is
//! guaranteed: the matrix is singular to rounding.

use crate::containers::matrix::{dof_node, dof_var, DofKey};
use crate::error::{PyrucastError, Result};
use faer::linalg::solvers::SolveCore;
use faer::{Conj, MatMut};

/// Columns of `A⁻¹` tried at most; the estimate settles in two or three.
const MAX_COLUMNS: usize = 5;

/// The index of the unknown that moves most when nothing holds it, if the
/// matrix is singular to rounding; `None` when it is not.
///
/// The square matrix comes as the CSC arrays `factors` was computed from.
fn free_unknown(
    col_ptr: &[usize],
    row_idx: &[usize],
    values: &[f64],
    factors: &dyn SolveCore<f64>,
) -> Option<usize> {
    let n = col_ptr.len() - 1;
    // The unit diagonal: `D A D`, whose inverse is `D⁻¹ A⁻¹ D⁻¹`. A relation has
    // no diagonal entry: once the others are scaled, its largest coefficient is
    // brought to one.
    let mut scale = vec![1.0; n];
    let mut relations = Vec::new();
    for j in 0..n {
        let diagonal = (col_ptr[j]..col_ptr[j + 1])
            .find(|&k| row_idx[k] == j)
            .map_or(0.0, |k| values[k].abs());
        if diagonal > 0.0 {
            scale[j] = 1.0 / diagonal.sqrt();
        } else {
            relations.push(j);
        }
    }
    let largest_coefficients: Vec<f64> = relations
        .iter()
        .map(|&j| {
            (col_ptr[j]..col_ptr[j + 1])
                .map(|k| values[k].abs() * scale[row_idx[k]])
                .fold(0.0, f64::max)
        })
        .collect();
    for (&j, &coefficient) in relations.iter().zip(&largest_coefficients) {
        if coefficient > 0.0 {
            scale[j] = 1.0 / coefficient;
        }
    }
    let norm = (0..n)
        .map(|j| {
            (col_ptr[j]..col_ptr[j + 1])
                .map(|k| values[k].abs() * scale[row_idx[k]] * scale[j])
                .sum::<f64>()
        })
        .fold(0.0, f64::max);
    let unscale = |v: &mut [f64]| v.iter_mut().zip(&scale).for_each(|(v, d)| *v /= d);

    let mut x = vec![1.0 / n as f64; n];
    let mut inverse_norm = 0.0;
    let mut column = None;
    let mut free = 0;
    for _ in 0..MAX_COLUMNS {
        unscale(&mut x);
        factors
            .solve_in_place_with_conj(Conj::No, MatMut::from_column_major_slice_mut(&mut x, n, 1));
        unscale(&mut x);
        if let Some(i) = x.iter().position(|v| !v.is_finite()) {
            return Some(i);
        }
        let size = x.iter().map(|v| v.abs()).sum::<f64>();
        if size <= inverse_norm {
            break;
        }
        inverse_norm = size;
        free = largest(&x);

        x.iter_mut().for_each(|v| *v = 1.0_f64.copysign(*v));
        unscale(&mut x);
        factors.solve_transpose_in_place_with_conj(
            Conj::No,
            MatMut::from_column_major_slice_mut(&mut x, n, 1),
        );
        unscale(&mut x);
        let next = largest(&x);
        if column == Some(next) {
            break;
        }
        column = Some(next);
        x.fill(0.0);
        x[next] = 1.0;
    }
    (norm * inverse_norm * f64::EPSILON > 1.0).then_some(free)
}

/// The index of the entry of largest magnitude.
fn largest(v: &[f64]) -> usize {
    let mut best = 0;
    for (i, x) in v.iter().enumerate() {
        if x.abs() > v[best].abs() {
            best = i;
        }
    }
    best
}

/// The unknowns of a system, one per column: what an error names them by.
pub(super) struct Unknowns<'a> {
    /// The variable names the keys index.
    pub(super) vars: &'a [String],
    pub(super) keys: &'a [DofKey],
}

impl Unknowns<'_> {
    /// Refuse a matrix that is singular to rounding, naming the unknown that
    /// moves most. Same arguments as [`free_unknown`].
    pub(super) fn check(
        &self,
        col_ptr: &[usize],
        row_idx: &[usize],
        values: &[f64],
        factors: &dyn SolveCore<f64>,
    ) -> Result<()> {
        let Some(free) = free_unknown(col_ptr, row_idx, values, factors) else {
            return Ok(());
        };
        let key = self.keys[free];
        Err(PyrucastError::Message(format!(
            "solve: the matrix is singular to rounding. What nothing holds moves most on \
             `{}` of node {} — check that the boundary conditions hold every part, and that \
             no relation repeats another",
            self.vars[dof_var(key) as usize],
            dof_node(key).0,
        )))
    }
}

// ─── Unit tests ────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ops::solver::lu::factorize_csc_arrays;

    /// `[[1, a], [b, 1]]` with its two unknowns in units `10¹²` apart: the units
    /// change the condition number by many orders of magnitude, not the verdict,
    /// which is the determinant's `1 − ab`.
    #[test]
    fn the_units_of_the_unknowns_do_not_make_a_matrix_singular() {
        let verdict = |a: f64, b: f64| {
            let (col_ptr, row_idx) = ([0, 2, 4], [0, 1, 0, 1]);
            let unit = 1e12;
            let values = [1.0, b * unit, a * unit, unit * unit];
            let lu = factorize_csc_arrays(2, &col_ptr, &row_idx, &values).unwrap();
            free_unknown(&col_ptr, &row_idx, &values, &lu)
        };
        assert_eq!(verdict(0.5, -0.25), None);
        assert_eq!(verdict(0.5, 1.99), None);
        assert!(verdict(0.5, 2.0).is_some());
    }
}
