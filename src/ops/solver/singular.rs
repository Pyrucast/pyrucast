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
//! coefficients, so that the units of the unknowns do not enter it.
//!
//! `‖A⁻¹‖₁` is estimated by Hager's method: starting from a vector `x`, solve
//! `A y = x`, then `Aᵀ w = sign(y)`, whose largest component names the column of
//! `A⁻¹` to try next. The search runs from two starts: a motion nothing holds
//! can be orthogonal to the first, and the search then settles on a part that is
//! held. It takes a few solves, and no factorization. Below the machine
//! precision, no digit of the solution is guaranteed: the matrix is singular to
//! rounding.

use crate::containers::matrix::{dof_node, dof_var, DofKey};
use crate::error::{PyrucastError, Result};
use faer::linalg::solvers::SolveCore;
use faer::{Conj, MatMut};

/// Vectors tried at most from each start; the estimate settles in two or three.
const MAX_COLUMNS: usize = 5;

const SINGULAR: &str = "solve: the matrix is singular to rounding";
const ADVICE: &str = "check that the boundary conditions hold every part, and that no relation \
                      repeats another";

/// The unknowns of a system, one per column: what an error names them by.
pub(super) struct Unknowns<'a> {
    /// The variable names the keys index.
    pub(super) vars: &'a [String],
    /// The node and the variable of each column.
    pub(super) keys: &'a [DofKey],
}

impl Unknowns<'_> {
    /// Refuse a square matrix that is singular to rounding, naming the unknown
    /// that moves most when the solves are finite. The matrix comes as the CSC
    /// arrays `factors` was computed from.
    pub(super) fn check(
        &self,
        col_ptr: &[usize],
        row_idx: &[usize],
        values: &[f64],
        factors: &dyn SolveCore<f64>,
    ) -> Result<()> {
        let n = col_ptr.len() - 1;
        let (rows, cols) = balance(col_ptr, row_idx, values);
        let norm = (0..n)
            .map(|j| {
                (col_ptr[j]..col_ptr[j + 1])
                    .map(|k| values[k].abs() * rows[row_idx[k]] * cols[j])
                    .sum::<f64>()
            })
            .fold(0.0, f64::max);
        // The inverse of `R A C` is `C⁻¹ A⁻¹ R⁻¹`.
        let unscale = |v: &mut [f64], by: &[f64]| v.iter_mut().zip(by).for_each(|(v, d)| *v /= d);

        // Uniform, then alternating and growing as LAPACK's `dlacn2`: a motion
        // orthogonal to the first, such as a rotation about the centre of a part,
        // is not in general orthogonal to that one.
        let last = (n - 1).max(1) as f64;
        let alternating = |i: usize| {
            let size = 1.0 + i as f64 / last;
            if i.is_multiple_of(2) {
                size
            } else {
                -size
            }
        };
        let starts = [vec![1.0; n], (0..n).map(alternating).collect()];
        let mut inverse_norm = 0.0;
        let mut free = 0;
        for mut x in starts {
            let total = x.iter().map(|v| v.abs()).sum::<f64>();
            x.iter_mut().for_each(|v| *v /= total);
            let mut reached = 0.0;
            let mut column = None;
            for _ in 0..MAX_COLUMNS {
                unscale(&mut x, &rows);
                factors.solve_in_place_with_conj(
                    Conj::No,
                    MatMut::from_column_major_slice_mut(&mut x, n, 1),
                );
                unscale(&mut x, &cols);
                // An exactly zero pivot: the division by it spreads to unknowns that
                // do not move, so none can be named.
                if x.iter().any(|v| !v.is_finite()) {
                    return Err(PyrucastError::Message(format!("{SINGULAR} — {ADVICE}")));
                }
                let size = x.iter().map(|v| v.abs()).sum::<f64>();
                if size <= reached {
                    break;
                }
                reached = size;
                if size > inverse_norm {
                    inverse_norm = size;
                    free = largest(&x);
                }

                x.iter_mut().for_each(|v| *v = 1.0_f64.copysign(*v));
                unscale(&mut x, &cols);
                factors.solve_transpose_in_place_with_conj(
                    Conj::No,
                    MatMut::from_column_major_slice_mut(&mut x, n, 1),
                );
                unscale(&mut x, &rows);
                let next = largest(&x);
                if column == Some(next) {
                    break;
                }
                column = Some(next);
                x.fill(0.0);
                x[next] = 1.0;
            }
        }
        if norm * inverse_norm * f64::EPSILON <= 1.0 {
            return Ok(());
        }
        let key = self.keys[free];
        Err(PyrucastError::Message(format!(
            "{SINGULAR}. What nothing holds moves most on `{}` of node {} — {ADVICE}",
            self.vars[dof_var(key) as usize],
            dof_node(key).0,
        )))
    }
}

/// The factors `(R, C)` of the rows and of the columns that take the units out
/// of a square CSC matrix `A`: `R A C` has a unit diagonal, and each relation a
/// largest coefficient of one.
///
/// A relation is an index without a diagonal entry. Released by the active set,
/// it has one, alone on its row, while its column keeps its coefficients: the
/// column is scaled by them, and the row brings the diagonal to one.
fn balance(col_ptr: &[usize], row_idx: &[usize], values: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let n = col_ptr.len() - 1;
    let mut row_sizes = vec![0usize; n];
    for &row in row_idx {
        row_sizes[row] += 1;
    }
    let mut rows = vec![1.0; n];
    // Each relation, or index that may be a released one, with its diagonal.
    let mut relations = Vec::new();
    for j in 0..n {
        let diagonal = (col_ptr[j]..col_ptr[j + 1])
            .find(|&k| row_idx[k] == j)
            .map_or(0.0, |k| values[k].abs());
        if diagonal > 0.0 {
            rows[j] = 1.0 / diagonal.sqrt();
        }
        if diagonal == 0.0 || row_sizes[j] == 1 {
            relations.push((j, diagonal));
        }
    }
    let mut cols = rows.clone();
    for &(j, _) in &relations {
        let coefficient = (col_ptr[j]..col_ptr[j + 1])
            .filter(|&k| row_idx[k] != j)
            .map(|k| values[k].abs() * rows[row_idx[k]])
            .fold(0.0, f64::max);
        if coefficient > 0.0 {
            cols[j] = 1.0 / coefficient;
        }
    }
    for (j, diagonal) in relations {
        rows[j] = if diagonal > 0.0 {
            1.0 / (cols[j] * diagonal)
        } else {
            cols[j]
        };
    }
    (rows, cols)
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

// ─── Unit tests ────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use crate::atoms::NodeId;
    use crate::containers::matrix::dof_key;
    use crate::ops::solver::lu::factorize_csc_arrays;

    /// The check of a square CSC matrix, column `j` being `u` of node `j`.
    fn check(col_ptr: &[usize], row_idx: &[usize], values: &[f64]) -> Result<()> {
        let n = col_ptr.len() - 1;
        let factors = factorize_csc_arrays(n, col_ptr, row_idx, values)?;
        let keys: Vec<DofKey> = (0..).take(n).map(|j| dof_key(NodeId(j), 0)).collect();
        let unknowns = Unknowns {
            vars: &["u".to_string()],
            keys: &keys,
        };
        unknowns.check(col_ptr, row_idx, values, &factors)
    }

    /// `[[1, a], [b, 1]]` with its two unknowns in units `10¹²` apart: the units
    /// change the condition number by many orders of magnitude, not the verdict,
    /// which is the determinant's `1 − ab`.
    #[test]
    fn the_units_of_the_unknowns_do_not_make_a_matrix_singular() {
        let verdict = |a: f64, b: f64| {
            let unit = 1e12;
            let values = [1.0, b * unit, a * unit, unit * unit];
            check(&[0, 2, 4], &[0, 1, 0, 1], &values)
        };
        verdict(0.5, -0.25).unwrap();
        verdict(0.5, 1.99).unwrap();
        verdict(0.5, 2.0).unwrap_err();
    }

    /// Two uncoupled blocks, the first regular and the second singular to
    /// rounding: nothing opposes its motion `(1, −1)`, which a uniform vector
    /// does not excite, and the largest column that vector finds is the first
    /// block's.
    #[test]
    fn a_held_part_does_not_hide_a_free_one() {
        let held = -0.9;
        let free = 1.0 - f64::EPSILON / 2.0;
        let values = [1.0, held, held, 1.0, 1.0, free, free, 1.0];
        let refusal = check(&[0, 2, 4, 6, 8], &[0, 1, 0, 1, 2, 3, 2, 3], &values)
            .unwrap_err()
            .to_string();
        assert!(
            refusal.contains("node 2") || refusal.contains("node 3"),
            "{refusal}"
        );
    }

    /// The only free motion is `(0, 1, −1)`, and the last pivot is exactly zero:
    /// the matrix is refused, and unknown 0, which does not move, is not named.
    #[test]
    fn a_zero_pivot_names_no_unknown() {
        let values = [2.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0];
        let refusal = check(&[0, 3, 6, 9], &[0, 1, 2, 0, 1, 2, 0, 1, 2], &values)
            .unwrap_err()
            .to_string();
        assert!(refusal.contains(SINGULAR), "{refusal}");
        assert!(!refusal.contains("node"), "{refusal}");
    }
}
