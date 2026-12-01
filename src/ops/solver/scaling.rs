//! Balancing a system before it is factorized: its unknowns, then its
//! relations.
//!
//! Two kinds of scale meet in one matrix. The unknowns of a formulation can
//! differ by many orders of magnitude: the pressure and the potential of an
//! acoustic fluid, `φ ≈ p/(ρω²)`, put entries of some 1e-12 and of some
//! hundreds side by side in `a − σb`, and the elimination loses the small
//! ones. And a Lagrange system `[[K, Cᵀ], [C, 0]]` mixes the stiffness of the
//! structure (`E·h`, some 10⁹ N/m for a steel part) with the coefficients of
//! the relations (1 for a clamp): factorized as assembled, the pivots of the
//! relation rows are a billion times smaller than the others, and a clamped
//! node of a steel bar keeps a displacement of a few millionths of the tip's.
//!
//! The cure takes two steps.
//!
//! 1. **Jacobi on the unknowns.** Each index `i` whose diagonal entry is
//!    nonzero is scaled by `d_i = 1/√|A_ii|`, on its row and its column
//!    alike: the scaled matrix has a unit diagonal, and a symmetric matrix
//!    stays symmetric. A relation row and a multiplier column have a zero
//!    diagonal and keep `d = 1`.
//! 2. **The relations, on that scaled matrix.** Relation `r` (its row, dual
//!    `imposed`, and its multiplier column, primal `lambda`) is multiplied by
//!
//!    ```text
//!    s_r = 1.5 · max_k |Ã|_k / max_k |ã_rk|
//!    ```
//!
//!    where `k` runs over the unknowns of the relation, `ã_rk` its scaled
//!    coefficients, and `|Ã|_k` the largest scaled entry of unknown `k`'s
//!    column in the rest of the matrix. An unknown with nothing to measure
//!    there falls back on the largest scaled entry of the whole matrix. One
//!    factor per relation, not one for all: a relation on a soft part, next
//!    to a part a thousand times stiffer, is brought to its own part's scale.
//!
//! The system solved is `R A C · y = R b`, with `R` and `C` diagonal (`d_i`
//! times `s_i` on a relation's row and multiplier column), and the solution is
//! `x = C y`: the same `x`, its small unknowns and its relations now holding
//! to round-off.

use crate::containers::matrix::{dof_node, dof_var, DofKey};
use crate::models::{IMPOSED, MULTIPLIER};

/// The diagonal scalings of the rows and of the columns of a square system.
pub(super) struct SystemScaling {
    /// One factor per row: `d_i`, times `s_r` on a relation row.
    rows: Vec<f64>,
    /// One factor per column: `d_j`, times `s_r` on a multiplier column.
    cols: Vec<f64>,
}

impl SystemScaling {
    /// The scaling of the square CSR `(offsets, cols, vals)`, its rows and
    /// columns named by `row_keys` / `col_keys` against `vars` — or `None`
    /// when it would change nothing (no nonzero diagonal entry and no
    /// relation): the matrix is then factorized as assembled.
    pub(super) fn of(
        vars: &[String],
        row_keys: &[DofKey],
        col_keys: &[DofKey],
        offsets: &[usize],
        cols: &[usize],
        vals: &[f64],
    ) -> Option<Self> {
        // 1. Jacobi: in a square matrix a row and its column share an index.
        let mut jacobi = vec![1.0_f64; col_keys.len()];
        for (r, d) in jacobi.iter_mut().enumerate().take(row_keys.len()) {
            let diagonal = (offsets[r]..offsets[r + 1])
                .find(|&k| cols[k] == r)
                .map_or(0.0, |k| vals[k].abs());
            if diagonal > 0.0 {
                *d = 1.0 / diagonal.sqrt();
            }
        }
        let scaled = |row: usize, k: usize| vals[k].abs() * jacobi[row] * jacobi[cols[k]];

        // 2. The relations, if any, on the scaled matrix.
        let imposed = vars.iter().position(|v| v == IMPOSED).map(|i| i as u32);
        let lambda = vars.iter().position(|v| v == MULTIPLIER).map(|i| i as u32);
        let is_relation_row: Vec<bool> = row_keys
            .iter()
            .map(|&k| Some(dof_var(k)) == imposed)
            .collect();
        let is_multiplier_col: Vec<bool> = col_keys
            .iter()
            .map(|&k| Some(dof_var(k)) == lambda)
            .collect();
        let has_relation = is_relation_row.iter().any(|&r| r);
        if !has_relation && jacobi.iter().all(|&d| d == 1.0) {
            return None;
        }

        // The scale of each unknown: its column's largest scaled entry outside
        // the relations, and the largest of all for the fallback — one pass.
        let mut column_scale = vec![0.0_f64; col_keys.len()];
        for (row, &relation) in is_relation_row.iter().enumerate() {
            if relation {
                continue;
            }
            for k in offsets[row]..offsets[row + 1] {
                let c = cols[k];
                column_scale[c] = column_scale[c].max(scaled(row, k));
            }
        }
        let largest = column_scale.iter().copied().fold(0.0_f64, f64::max);
        // Nothing at all to measure against: the relations keep their scale.
        let fallback = if largest.is_finite() && largest > f64::MIN_POSITIVE {
            largest
        } else {
            1.0
        };

        // Each relation's multiplier column, found by its multiplier node.
        let lambda_col_of: std::collections::HashMap<u32, usize> = col_keys
            .iter()
            .enumerate()
            .filter(|&(c, _)| is_multiplier_col[c])
            .map(|(c, &key)| (dof_node(key).0, c))
            .collect();

        let mut rows = jacobi[..row_keys.len()].to_vec();
        let mut col_factors = jacobi.clone();
        for (row, &relation) in is_relation_row.iter().enumerate() {
            if !relation {
                continue;
            }
            // A relation row holds its coefficients on primal columns only.
            let (mut stiffness, mut coefficient) = (0.0_f64, 0.0_f64);
            for k in offsets[row]..offsets[row + 1] {
                stiffness = stiffness.max(column_scale[cols[k]]);
                coefficient = coefficient.max(scaled(row, k));
            }
            if stiffness <= f64::EPSILON * fallback {
                stiffness = fallback;
            }
            let factor = if coefficient > 0.0 {
                1.5 * stiffness / coefficient
            } else {
                1.0
            };
            rows[row] *= factor;
            if let Some(&c) = lambda_col_of.get(&dof_node(row_keys[row]).0) {
                col_factors[c] *= factor;
            }
        }
        Some(Self {
            rows,
            cols: col_factors,
        })
    }

    /// Whether the rows and the columns are scaled alike — what keeps a
    /// symmetric matrix symmetric once scaled.
    pub(super) fn is_symmetric(&self) -> bool {
        self.rows == self.cols
    }

    /// `R A C`: the values of the CSR `(offsets, cols, vals)`, scaled.
    pub(super) fn scale_csr(&self, offsets: &[usize], cols: &[usize], vals: &[f64]) -> Vec<f64> {
        let mut out = Vec::with_capacity(vals.len());
        for row in 0..offsets.len() - 1 {
            let r = self.rows[row];
            for k in offsets[row]..offsets[row + 1] {
                out.push(r * vals[k] * self.cols[cols[k]]);
            }
        }
        out
    }

    /// `R A C` on CSC values: column `j` scaled by its factor, each entry by
    /// its row's.
    pub(super) fn scale_csc(&self, col_offsets: &[usize], row_indices: &[usize], vals: &mut [f64]) {
        for col in 0..col_offsets.len() - 1 {
            let c = self.cols[col];
            for k in col_offsets[col]..col_offsets[col + 1] {
                vals[k] *= self.rows[row_indices[k]] * c;
            }
        }
    }

    /// The right-hand side of the scaled system: `R b`, in place.
    pub(super) fn scale_rhs(&self, b: &mut [f64]) {
        for (v, r) in b.iter_mut().zip(&self.rows) {
            *v *= r;
        }
    }

    /// The solution of the original system from the scaled one's: `x = C y`,
    /// in place.
    pub(super) fn unscale_solution(&self, y: &mut [f64]) {
        for (v, c) in y.iter_mut().zip(&self.cols) {
            *v *= c;
        }
    }

    /// The factor of row `row`.
    pub(super) fn row(&self, row: usize) -> f64 {
        self.rows[row]
    }

    /// The factor of column `col`.
    pub(super) fn col(&self, col: usize) -> f64 {
        self.cols[col]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::atoms::NodeId;
    use crate::containers::matrix::dof_key;

    /// Two unknowns of stiffness 1 and 1000, one relation on each, of
    /// coefficients 1 and 2. Jacobi brings both unknowns to a unit diagonal
    /// (`1` and `1/√1000`); each relation then takes its own unknown's scaled
    /// scale, `1.5 · 1 / |a d|` — 1.5 and `1.5·√1000/2` — on its row and its
    /// multiplier column.
    #[test]
    fn the_unknowns_are_balanced_then_each_relation_takes_its_own_scale() {
        let vars: Vec<String> = ["u", "f", IMPOSED, MULTIPLIER]
            .iter()
            .map(|s| s.to_string())
            .collect();
        let (u, f, imposed, lambda) = (0, 1, 2, 3);
        // Rows: f(0), f(1), imposed(m0), imposed(m1); columns: u(0), u(1),
        // lambda(m0), lambda(m1).
        let (n0, n1, m0, m1) = (NodeId(0), NodeId(1), NodeId(2), NodeId(3));
        let row_keys = [
            dof_key(n0, f),
            dof_key(n1, f),
            dof_key(m0, imposed),
            dof_key(m1, imposed),
        ];
        let col_keys = [
            dof_key(n0, u),
            dof_key(n1, u),
            dof_key(m0, lambda),
            dof_key(m1, lambda),
        ];
        // [[1, 0, 1, 0], [0, 1000, 0, 2], [1, 0, 0, 0], [0, 2, 0, 0]]
        let offsets = [0, 2, 4, 5, 6];
        let cols = [0, 2, 1, 3, 0, 1];
        let vals = [1.0, 1.0, 1000.0, 2.0, 1.0, 2.0];
        let s = SystemScaling::of(&vars, &row_keys, &col_keys, &offsets, &cols, &vals)
            .expect("unknowns and relations to scale");
        let soft = 1.0 / 1000f64.sqrt();
        let close = |a: f64, b: f64| (a - b).abs() <= 1e-12 * b;
        assert!(close(s.row(0), 1.0) && close(s.row(1), soft));
        assert!(close(s.col(0), 1.0) && close(s.col(1), soft));
        let second = 1.5 / (2.0 * soft);
        assert!(close(s.row(2), 1.5) && close(s.row(3), second));
        assert!(close(s.col(2), 1.5) && close(s.col(3), second));
        assert!(s.is_symmetric());
    }
}
