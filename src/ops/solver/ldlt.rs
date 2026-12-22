//! The sparse `L·D·Lᵀ` of a symmetric matrix, definite or not
//! ([`SolveMethod::Ldlt`](super::SolveMethod::Ldlt)).
//!
//! faer's supernodal factorization stores one triangle and searches its pivots
//! (one row, or two together) **inside** a supernode only: a block of
//! neighbouring columns factorized as one dense matrix. The order in which the
//! unknowns are eliminated must therefore bring no zero pivot of its own, and a
//! Lagrange multiplier has one: its diagonal is zero until an unknown it binds
//! has been eliminated. [`elimination_order`] sees to that.

use crate::error::{PyrucastError, Result};

use faer::dyn_stack::{MemBuffer, MemStack};
use faer::linalg::solvers::{ShapeCore, SolveCore};
use faer::perm::PermRef;
use faer::sparse::linalg::amd;
use faer::sparse::linalg::cholesky::{
    factorize_symbolic_cholesky, CholeskySymbolicParams, IntranodeLbltRef, SymbolicCholesky,
    SymmetricOrdering,
};
use faer::sparse::linalg::SupernodalThreshold;
use faer::sparse::{SparseColMatRef, SymbolicSparseColMatRef};
use faer::{Conj, MatMut, Side};

/// A computed `L·D·Lᵀ`, `D` made of 1×1 and 2×2 blocks.
pub(crate) struct SparseLdlt {
    symbolic: SymbolicCholesky<usize>,
    /// `L`, with the diagonal of `D` in place of its unit diagonal.
    values: Vec<f64>,
    /// The off-diagonal term of each 2×2 block of `D`, zero elsewhere.
    subdiag: Vec<f64>,
    /// The pivots chosen inside the supernodes, and the inverse permutation.
    pivots: Vec<usize>,
    pivots_inv: Vec<usize>,
}

impl SparseLdlt {
    /// Factorize a symmetric matrix given as borrowed CSC arrays, both
    /// triangles present.
    pub(super) fn new(
        n: usize,
        col_ptr: &[usize],
        row_idx: &[usize],
        values: &[f64],
    ) -> Result<Self> {
        let pattern = SymbolicSparseColMatRef::<usize>::new_checked(n, n, col_ptr, None, row_idx);
        let a = SparseColMatRef::<usize, f64>::new(pattern, values);
        let failed = |e| PyrucastError::Message(format!("solve: LDLt could not be set up: {e:?}"));
        let (order, rank) = elimination_order(a).map_err(failed)?;
        let symbolic = factorize_symbolic_cholesky(
            pattern,
            Side::Lower,
            SymmetricOrdering::Custom(PermRef::new_checked(&order, &rank, n)),
            CholeskySymbolicParams {
                // The other kernel, column by column, searches no pivot at all.
                supernodal_flop_ratio_threshold: SupernodalThreshold::FORCE_SUPERNODAL,
                ..Default::default()
            },
        )
        .map_err(failed)?;

        let par = faer::get_global_parallelism();
        let mut out = SparseLdlt {
            values: vec![0.0; symbolic.len_val()],
            subdiag: vec![0.0; n],
            pivots: vec![0; n],
            pivots_inv: vec![0; n],
            symbolic,
        };
        let scratch = out
            .symbolic
            .factorize_numeric_intranode_lblt_scratch::<f64>(par, Default::default());
        out.symbolic.factorize_numeric_intranode_lblt(
            &mut out.values,
            &mut out.subdiag,
            &mut out.pivots,
            &mut out.pivots_inv,
            a,
            Side::Lower,
            par,
            MemStack::new(&mut MemBuffer::new(scratch)),
            Default::default(),
        );
        Ok(out)
    }
}

impl ShapeCore for SparseLdlt {
    fn nrows(&self) -> usize {
        self.pivots.len()
    }

    fn ncols(&self) -> usize {
        self.pivots.len()
    }
}

impl SolveCore<f64> for SparseLdlt {
    fn solve_in_place_with_conj(&self, conj: Conj, x: MatMut<'_, f64>) {
        let par = faer::get_global_parallelism();
        let scratch = self.symbolic.solve_in_place_scratch::<f64>(x.ncols(), par);
        IntranodeLbltRef::new(
            &self.symbolic,
            &self.values,
            &self.subdiag,
            PermRef::new_checked(&self.pivots, &self.pivots_inv, self.pivots.len()),
        )
        .solve_in_place_with_conj(
            conj,
            x,
            par,
            MemStack::new(&mut MemBuffer::new(scratch)),
        );
    }

    /// A symmetric matrix is its own transpose.
    fn solve_transpose_in_place_with_conj(&self, conj: Conj, x: MatMut<'_, f64>) {
        self.solve_in_place_with_conj(conj, x);
    }
}

/// The order in which the unknowns of `a` are eliminated, and the rank of each.
///
/// It is the approximate minimum degree order, which keeps the factor small,
/// with one change: an unknown whose diagonal is zero — a multiplier — comes
/// right after the last unknown it is coupled to. By then those unknowns have
/// put `−C·K⁻¹·Cᵀ` on its diagonal. Left alone, a multiplier has so few
/// neighbours that the minimum degree order takes it first, on its zero.
fn elimination_order(
    a: SparseColMatRef<'_, usize, f64>,
) -> std::result::Result<(Vec<usize>, Vec<usize>), faer::sparse::FaerError> {
    let n = a.ncols();
    let (mut order, mut rank) = (vec![0; n], vec![0; n]);
    let scratch = amd::order_scratch::<usize>(n, a.row_idx().len());
    amd::order(
        &mut order,
        &mut rank,
        a.symbolic(),
        Default::default(),
        MemStack::new(&mut MemBuffer::new(scratch)),
    )?;

    let has_pivot: Vec<bool> = (0..n)
        .map(|j| {
            std::iter::zip(a.row_idx_of_col(j), a.val_of_col(j)).any(|(i, &v)| i == j && v != 0.0)
        })
        .collect();
    // Twice the rank, plus one for what follows the unknown of that rank; the
    // sort is stable, so the multipliers of one unknown keep their order.
    let key: Vec<usize> = (0..n)
        .map(|j| {
            let bound = std::iter::zip(a.row_idx_of_col(j), a.val_of_col(j))
                .filter(|&(i, &v)| v != 0.0 && has_pivot[i])
                .map(|(i, _)| rank[i])
                .max();
            match bound {
                Some(last) if !has_pivot[j] => 2 * last + 1,
                _ => 2 * rank[j],
            }
        })
        .collect();
    order.sort_by_key(|&j| key[j]);
    for (r, &j) in order.iter().enumerate() {
        rank[j] = r;
    }
    Ok((order, rank))
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::linalg::solvers::Solve;
    use nalgebra::{DMatrix, DVector};

    /// Factorize `a`, solve for a known `x`, and return the largest error.
    fn error(a: &DMatrix<f64>) -> f64 {
        let n = a.ncols();
        let (mut col_ptr, mut row_idx, mut values) = (vec![0], vec![], vec![]);
        for j in 0..n {
            for i in (0..n).filter(|&i| a[(i, j)] != 0.0) {
                row_idx.push(i);
                values.push(a[(i, j)]);
            }
            col_ptr.push(row_idx.len());
        }
        let ldlt = SparseLdlt::new(n, &col_ptr, &row_idx, &values).unwrap();
        let x = DVector::from_fn(n, |i, _| (i as f64).sin() + 2.0);
        let mut got = a * &x;
        ldlt.solve_in_place(MatMut::from_column_major_slice_mut(
            got.as_mut_slice(),
            n,
            1,
        ));
        (got - x).amax()
    }

    /// A chain of springs nothing holds, then relations binding several
    /// unknowns each and sharing some: every multiplier has to wait for the
    /// last of its own.
    #[test]
    fn relations_sharing_their_unknowns_find_their_pivots() {
        let (springs, relations): (usize, [&[(usize, f64)]; 4]) = (
            40,
            [
                &[(0, 1.0), (39, -1.0)],
                &[(0, 1.0), (20, 1.0), (39, 1.0)],
                &[(19, 2.0), (20, -1.0)],
                &[(7, 1.0)],
            ],
        );
        let n = springs + relations.len();
        let mut a = DMatrix::zeros(n, n);
        for i in 0..springs - 1 {
            a[(i, i)] += 1.0;
            a[(i + 1, i + 1)] += 1.0;
            a[(i, i + 1)] -= 1.0;
            a[(i + 1, i)] -= 1.0;
        }
        for (r, terms) in relations.iter().enumerate() {
            for &(k, c) in terms.iter() {
                a[(springs + r, k)] = c;
                a[(k, springs + r)] = c;
            }
        }
        let e = error(&a);
        assert!(e < 1e-10, "{e:e}");
    }

    /// Two zero diagonals coupled to each other only: no order gives either a
    /// pivot of its own, a 2×2 block does.
    #[test]
    fn two_coupled_zero_diagonals_make_one_pivot() {
        let e = error(&DMatrix::from_row_slice(2, 2, &[0.0, 3.0, 3.0, 0.0]));
        assert!(e < 1e-14, "{e:e}");
    }
}
