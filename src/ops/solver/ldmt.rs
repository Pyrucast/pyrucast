//! The sparse `L·D·Mᵀ` of a matrix whose non-zeros sit symmetrically while its
//! values do not ([`SolveMethod::Ldmt`](super::SolveMethod::Ldmt)).
//!
//! It is [`ldlt`](super::ldlt) with a second triangle: `M` takes the place of
//! the second `L` of a symmetric factorization. Both have the same non-zeros, so
//! the care taken with the relations, the order of elimination and the search of
//! the pivots are the same.
//!
//! faer has no such factorization. This one takes from it what the two have in
//! common, the place of the non-zeros and the dense kernels, and follows the
//! course of its supernodal `L·D·Lᵀ`: the columns are grouped into **blocks**
//! that share their non-zeros, each stored as two dense panels, one for `L` and
//! one for `M`, and factorized in turn once the blocks before it have been
//! subtracted.

use super::ldlt::{
    relations, stiffen_rhs, stiffen_transposed_solution, stiffened, symbolic_cholesky, zeroed,
    Relation,
};
use super::lu::transpose_to_csc;
use crate::error::{PyrucastError, Result};

use faer::dyn_stack::{MemBuffer, MemStack, StackReq};
use faer::linalg::lu::partial_pivoting::factor::{lu_in_place, lu_in_place_scratch};
use faer::linalg::matmul::matmul;
use faer::linalg::solvers::{ShapeCore, SolveCore};
use faer::linalg::triangular_solve::{
    solve_lower_triangular_in_place, solve_unit_lower_triangular_in_place,
    solve_unit_upper_triangular_in_place, solve_upper_triangular_in_place,
};
use faer::perm::{permute_cols_in_place, permute_cols_in_place_scratch};
use faer::sparse::linalg::cholesky::supernodal::SymbolicSupernodalCholesky;
use faer::sparse::linalg::cholesky::{SymbolicCholesky, SymbolicCholeskyRaw};
use faer::sparse::{SparseColMatRef, SymbolicSparseColMatRef};
use faer::{Accum, Conj, Mat, MatMut, MatRef};

/// A computed `L·D·Mᵀ`.
pub(crate) struct SparseLdmt {
    symbolic: SymbolicCholesky<usize>,
    /// The panels of `L`, whose unit diagonal is not stored.
    l_values: Vec<f64>,
    /// The panels of `M·D`.
    md_values: Vec<f64>,
    /// The pivots: in each block, the row each row was exchanged for.
    pivots: Vec<usize>,
    /// The relations that [`stiffened`] the matrix.
    relations: Vec<Relation>,
}

impl SparseLdmt {
    /// Factorize a matrix given as borrowed **CSR** arrays, `multipliers` being
    /// the rows of its relations. An error if a non-zero `(i, j)` has no
    /// counterpart `(j, i)`, on a zero pivot, or if the memory is too short.
    pub(super) fn new(
        n: usize,
        offsets: &[usize],
        cols: &[usize],
        values: &[f64],
        multipliers: &[usize],
    ) -> Result<Self> {
        let row = |i: usize| &cols[offsets[i]..offsets[i + 1]];
        if let Some((i, j)) = (0..n)
            .flat_map(|i| row(i).iter().map(move |&j| (i, j)))
            .find(|&(i, j)| row(j).binary_search(&i).is_err())
        {
            return Err(PyrucastError::Message(format!(
                "solve: method \"ldmt\" needs the non-zeros of the matrix to sit \
                 symmetrically, and this one stores row {i}, column {j} but not row {j}, \
                 column {i}. Solve with the LU."
            )));
        }
        // Read by columns, the rows of `A` are the columns of its transpose: a
        // relation is read down one of them.
        let pattern = SymbolicSparseColMatRef::<usize>::new_checked(n, n, offsets, None, cols);
        let rows = SparseColMatRef::<usize, f64>::new(pattern, values);
        let relations = relations(rows, multipliers);
        let rows = stiffened(rows, &relations, false);
        let rows = rows.as_ref();
        let (col_ptr, row_idx, values) =
            transpose_to_csc(n, rows.col_ptr(), rows.symbolic().row_idx(), rows.val());
        let pattern = SymbolicSparseColMatRef::<usize>::new_checked(n, n, &col_ptr, None, &row_idx);
        let columns = SparseColMatRef::<usize, f64>::new(pattern, &values);

        let failed = |e| PyrucastError::Message(format!("solve: LDMt could not be set up: {e:?}"));
        let symbolic = symbolic_cholesky(columns.symbolic(), &relations).map_err(failed)?;
        let mut out = SparseLdmt {
            l_values: zeroed(symbolic.len_val()).map_err(failed)?,
            md_values: zeroed(symbolic.len_val()).map_err(failed)?,
            pivots: vec![0; n],
            symbolic,
            relations,
        };
        out.factorize(columns, rows)?;
        Ok(out)
    }

    /// Fill the panels from the columns of `A` and from its rows, which are the
    /// columns of its transpose.
    fn factorize(
        &mut self,
        columns: SparseColMatRef<'_, usize, f64>,
        rows: SparseColMatRef<'_, usize, f64>,
    ) -> Result<()> {
        let par = faer::get_global_parallelism();
        let (blocks, order, rank) = blocks(&self.symbolic);
        let panel_at = blocks.col_ptr_for_val();
        let mut block_of = vec![0; order.len()];
        let mut scratch = StackReq::EMPTY;
        for s in 0..blocks.n_supernodes() {
            let (start, end) = (blocks.supernode_begin()[s], blocks.supernode_end()[s]);
            block_of[start..end].fill(s);
            let (width, below) = (end - start, blocks.supernode(s).pattern().len());
            scratch = StackReq::any_of(&[
                scratch,
                lu_in_place_scratch::<usize, f64>(width, width, par, Default::default()),
                permute_cols_in_place_scratch::<usize, f64>(below, width),
            ]);
        }
        let mut scratch = MemBuffer::new(scratch);
        let stack = MemStack::new(&mut scratch);
        // Of each block, the blocks before it that have rows among its columns,
        // and the first of these rows.
        let mut reached_by = vec![Vec::new(); blocks.n_supernodes()];
        // Where a row of the matrix stands in the panels being filled.
        let mut place = vec![0; order.len()];
        let mut pivots_inv = vec![0; order.len()];
        let mut product = Vec::new();

        for s in 0..blocks.n_supernodes() {
            let (start, end) = (blocks.supernode_begin()[s], blocks.supernode_end()[s]);
            let below = blocks.supernode(s).pattern();
            let width = end - start;
            for i in start..end {
                place[i] = i - start;
            }
            for (k, &i) in below.iter().enumerate() {
                place[i] = width + k;
            }
            // The panels of the blocks before this one are done.
            let (l_done, l) = self.l_values.split_at_mut(panel_at[s]);
            let (md_done, md) = self.md_values.split_at_mut(panel_at[s]);
            let size = panel_at[s + 1] - panel_at[s];
            let height = width + below.len();
            let mut l = MatMut::from_column_major_slice_mut(&mut l[..size], height, width);
            let mut md = MatMut::from_column_major_slice_mut(&mut md[..size], height, width);

            // The panel of `L` takes the whole diagonal block, that of `M` what is
            // under it.
            for (panel, a, first) in [(&mut l, columns, start), (&mut md, rows, end)] {
                for j in start..end {
                    let column = std::iter::zip(a.row_idx_of_col(order[j]), a.val_of_col(order[j]));
                    for (i, &v) in column.filter(|&(i, _)| rank[i] >= first) {
                        panel[(place[rank[i]], j - start)] = v;
                    }
                }
            }

            for (d, first) in std::mem::take(&mut reached_by[s]) {
                let (l_before, pattern) = panel(blocks, l_done, d);
                let (md_before, _) = panel(blocks, md_done, d);
                let reached = &pattern[first..];
                let inside = reached.partition_point(|&i| i < end);
                let first_row = l_before.ncols() + first;
                for (panel, left, right, skipped) in [
                    (&mut l, l_before, md_before, 0),
                    (&mut md, md_before, l_before, inside),
                ] {
                    let rows = &reached[skipped..];
                    let size = rows.len() * inside;
                    if product.len() < size {
                        product.resize(size, 0.0);
                    }
                    let mut product = MatMut::from_column_major_slice_mut(
                        &mut product[..size],
                        rows.len(),
                        inside,
                    );
                    matmul(
                        product.as_mut(),
                        Accum::Replace,
                        left.subrows(first_row + skipped, rows.len()),
                        right.subrows(first_row, inside).transpose(),
                        1.0,
                        par,
                    );
                    for (c, &j) in reached[..inside].iter().enumerate() {
                        for (r, &i) in rows.iter().enumerate() {
                            panel[(place[i], j - start)] -= product[(r, c)];
                        }
                    }
                }
                if let Some(&next) = reached.get(inside) {
                    reached_by[block_of[next]].push((d, first + inside));
                }
            }
            if let Some(&next) = below.first() {
                reached_by[block_of[next]].push((s, 0));
            }

            // `P·A = L·(D·Mᵀ)` on the diagonal block, then what is under it.
            let (mut l_top, mut l_below) = l.split_at_row_mut(width);
            let (mut md_top, mut md_below) = md.split_at_row_mut(width);
            let (_, exchanges) = lu_in_place(
                l_top.as_mut(),
                &mut self.pivots[start..end],
                &mut pivots_inv[start..end],
                par,
                stack,
                Default::default(),
            );
            for j in 0..width {
                let pivot = l_top[(j, j)];
                if pivot == 0.0 || !pivot.is_finite() {
                    return Err(PyrucastError::Message(format!(
                        "solve: ldmt failed (matrix is singular, or needs pivots this method \
                         does not look for): no pivot at step {}. The LU looks for its \
                         pivots in the whole matrix.",
                        start + j
                    )));
                }
                for i in 0..=j {
                    md_top[(j, i)] = l_top[(i, j)];
                }
            }
            permute_cols_in_place(md_below.as_mut(), exchanges, stack);
            solve_unit_lower_triangular_in_place(
                l_top.as_ref(),
                md_below.as_mut().transpose_mut(),
                par,
            );
            solve_lower_triangular_in_place(md_top.as_ref(), l_below.as_mut().transpose_mut(), par);
        }
        Ok(())
    }

    /// Solve `Â·x = b` in place, or `Âᵀ·x = b` if `transposed`, `Â` being the
    /// [`stiffened`] matrix. With `P` the exchanges of a block, its columns of `Â`
    /// are `Pᵀ·L` times its rows of `D·Mᵀ`: the transpose swaps the two panels,
    /// and the exchanges come last.
    fn substitute(&self, mut x: MatMut<'_, f64>, transposed: bool) {
        let par = faer::get_global_parallelism();
        let (blocks, order, rank) = blocks(&self.symbolic);
        let (descent, ascent) = if transposed {
            (&self.md_values, &self.l_values)
        } else {
            (&self.l_values, &self.md_values)
        };
        let k = x.ncols();
        let mut y = Mat::from_fn(x.nrows(), k, |i, j| x[(order[i], j)]);
        let tallest = (0..blocks.n_supernodes())
            .map(|s| panel(blocks, descent, s).0.nrows())
            .max();
        let mut buffer = Mat::zeros(tallest.unwrap_or(0), k);

        for s in 0..blocks.n_supernodes() {
            let start = blocks.supernode_begin()[s];
            let (done, below) = panel(blocks, descent, s);
            let width = done.ncols();
            let (done_top, done_below) = done.split_at_row(width);
            let (mut top, rest) = buffer.as_mut().split_at_row_mut(width);
            let block = y.as_ref().subrows(start, width);
            if transposed {
                top.copy_from(block);
                solve_lower_triangular_in_place(done_top, top.as_mut(), par);
            } else {
                for j in 0..k {
                    for (i, &from) in self.pivots[start..start + width].iter().enumerate() {
                        top[(i, j)] = block[(from, j)];
                    }
                }
                solve_unit_lower_triangular_in_place(done_top, top.as_mut(), par);
            }
            // The unknowns of the block, out of the rows below.
            let mut push = rest.subrows_mut(0, below.len());
            matmul(
                push.as_mut(),
                Accum::Replace,
                done_below,
                top.as_ref(),
                1.0,
                par,
            );
            y.as_mut().subrows_mut(start, width).copy_from(&top);
            for j in 0..k {
                for (r, &i) in below.iter().enumerate() {
                    y[(i, j)] -= push[(r, j)];
                }
            }
        }
        for s in (0..blocks.n_supernodes()).rev() {
            let start = blocks.supernode_begin()[s];
            let (left, below) = panel(blocks, ascent, s);
            let width = left.ncols();
            let (left_top, left_below) = left.split_at_row(width);
            let mut known = buffer.as_mut().subrows_mut(0, below.len());
            for j in 0..k {
                for (r, &i) in below.iter().enumerate() {
                    known[(r, j)] = y[(i, j)];
                }
            }
            let mut top = y.as_mut().subrows_mut(start, width);
            matmul(
                top.as_mut(),
                Accum::Add,
                left_below.transpose(),
                known.as_ref(),
                -1.0,
                par,
            );
            if transposed {
                solve_unit_upper_triangular_in_place(left_top.transpose(), top.as_mut(), par);
                let mut exchanged = buffer.as_mut().subrows_mut(0, width);
                exchanged.copy_from(&top);
                for j in 0..k {
                    for (i, &to) in self.pivots[start..start + width].iter().enumerate() {
                        top[(to, j)] = exchanged[(i, j)];
                    }
                }
            } else {
                solve_upper_triangular_in_place(left_top.transpose(), top, par);
            }
        }
        for j in 0..k {
            for (i, &r) in rank.iter().enumerate() {
                x[(i, j)] = y[(r, j)];
            }
        }
    }
}

impl ShapeCore for SparseLdmt {
    fn nrows(&self) -> usize {
        self.pivots.len()
    }

    fn ncols(&self) -> usize {
        self.pivots.len()
    }
}

/// The values are real: there is nothing to conjugate.
impl SolveCore<f64> for SparseLdmt {
    fn solve_in_place_with_conj(&self, _: Conj, mut x: MatMut<'_, f64>) {
        stiffen_rhs(&self.relations, x.as_mut());
        self.substitute(x, false);
    }

    fn solve_transpose_in_place_with_conj(&self, _: Conj, mut x: MatMut<'_, f64>) {
        self.substitute(x.as_mut(), true);
        stiffen_transposed_solution(&self.relations, x);
    }
}

/// The blocks of columns, the order in which the unknowns are eliminated, and
/// the rank of each.
fn blocks(
    symbolic: &SymbolicCholesky<usize>,
) -> (&SymbolicSupernodalCholesky<usize>, &[usize], &[usize]) {
    let SymbolicCholeskyRaw::Supernodal(blocks) = symbolic.raw() else {
        unreachable!("symbolic_cholesky asks for blocks");
    };
    let (order, rank) = symbolic
        .perm()
        .expect("ordered by symbolic_cholesky")
        .arrays();
    (blocks, order, rank)
}

/// The panel of block `s` in `values`, its diagonal block on top, and the rows
/// under it.
fn panel<'a>(
    blocks: &'a SymbolicSupernodalCholesky<usize>,
    values: &'a [f64],
    s: usize,
) -> (MatRef<'a, f64>, &'a [usize]) {
    let width = blocks.supernode_end()[s] - blocks.supernode_begin()[s];
    let below = blocks.supernode(s).pattern();
    let at = blocks.col_ptr_for_val();
    let values = &values[at[s]..at[s + 1]];
    (
        MatRef::from_column_major_slice(values, width + below.len(), width),
        below,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::linalg::solvers::Solve;
    use nalgebra::DMatrix;
    use nalgebra_sparse::CsrMatrix;

    /// Factorize `a`, its unknowns from `first_multiplier` on being the
    /// multipliers, solve for two known solutions at once, with `a` then with its
    /// transpose, and return the largest error.
    fn error(a: &DMatrix<f64>, first_multiplier: usize) -> Result<f64> {
        let n = a.ncols();
        let csr = CsrMatrix::from(a);
        let (offsets, cols, values) = csr.csr_data();
        let multipliers: Vec<usize> = (first_multiplier..n).collect();
        let ldmt = SparseLdmt::new(n, offsets, cols, values, &multipliers)?;
        let x = DMatrix::from_fn(n, 2, |i, j| ((i + 5 * j) as f64).sin() + 2.0);
        let (mut got, mut transposed) = (a * &x, a.transpose() * &x);
        ldmt.solve_in_place(MatMut::from_column_major_slice_mut(
            got.as_mut_slice(),
            n,
            2,
        ));
        ldmt.solve_transpose_in_place(MatMut::from_column_major_slice_mut(
            transposed.as_mut_slice(),
            n,
            2,
        ));
        Ok((got - &x).amax().max((transposed - x).amax()))
    }

    /// Couple `i` and `j`, each pulling on the other with its own strength.
    fn add_spring(a: &mut DMatrix<f64>, i: usize, j: usize) {
        a[(i, i)] += 1.3;
        a[(i, j)] -= 1.3;
        a[(j, j)] += 0.7;
        a[(j, i)] -= 0.7;
    }

    /// A grid gives many blocks, each reached by several before it.
    #[test]
    fn a_non_symmetric_grid_is_solved() {
        let side = 25;
        let mut a = DMatrix::from_diagonal_element(side * side, side * side, 0.01);
        for (x, y) in (0..side).flat_map(|y| (0..side).map(move |x| (x, y))) {
            let i = x + side * y;
            if x + 1 < side {
                add_spring(&mut a, i, i + 1);
            }
            if y + 1 < side {
                add_spring(&mut a, i, i + side);
            }
        }
        let e = error(&a, side * side).unwrap();
        assert!(e < 1e-11, "{e:e}");
    }

    /// A chain of non-symmetric springs held by its relations only, one of them
    /// through an unknown without stiffness. Each multiplier pushes on other
    /// proportions than its relation reads: the stiffness it adds is built from
    /// both, and the right-hand side follows.
    #[test]
    fn relations_whose_multiplier_pushes_otherwise_find_their_pivots() {
        let springs = 30;
        let (reference, first, second) = (springs, springs + 1, springs + 2);
        let mut a = DMatrix::zeros(springs + 3, springs + 3);
        for i in 0..springs - 1 {
            add_spring(&mut a, i, i + 1);
        }
        for (relation, unknown, coefficient, push) in [
            (first, 3, 1.0, 1.0),
            (first, 17, -0.4, -0.9),
            (first, reference, -0.6, -0.1),
            (second, reference, 2.0, 1.0),
        ] {
            a[(relation, unknown)] = coefficient;
            a[(unknown, relation)] = push;
        }
        let e = error(&a, first).unwrap();
        // Its condition number is 1e5: a dense LU is no closer.
        assert!(e < 1e-10, "{e:e}");
    }

    /// The second row is twice the first: no pivot is left for it.
    #[test]
    fn a_zero_pivot_is_refused() {
        let a = DMatrix::from_row_slice(2, 2, &[1.0, 3.0, 2.0, 6.0]);
        let err = error(&a, 2).unwrap_err().to_string();
        assert!(err.contains("no pivot at step 1"), "{err}");
    }
}
