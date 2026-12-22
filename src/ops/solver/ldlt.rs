//! The sparse `L·D·Lᵀ` of a symmetric matrix, definite or not
//! ([`SolveMethod::Ldlt`](super::SolveMethod::Ldlt)).
//!
//! faer's supernodal factorization stores one triangle and searches its pivots
//! (one row, or two together) **inside** a supernode only: a block of
//! neighbouring columns factorized as one dense matrix. The order in which the
//! unknowns are eliminated must therefore bring no zero pivot of its own, and a
//! Lagrange multiplier has one: its diagonal is zero until an unknown it binds
//! has been eliminated. [`stiffened`] and
//! [`elimination_order`] see to that.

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
use faer::sparse::{
    FaerError, SparseColMat, SparseColMatRef, SymbolicSparseColMat, SymbolicSparseColMatRef,
};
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
    /// The relations that [`stiffened`] the matrix: a right-hand side takes the
    /// same change.
    relations: Vec<Relation>,
}

impl SparseLdlt {
    /// Factorize a symmetric matrix given as borrowed CSC arrays, both
    /// triangles present. `multipliers` are the indices of its Lagrange
    /// multipliers, each the row of its relation as well.
    pub(super) fn new(
        n: usize,
        col_ptr: &[usize],
        row_idx: &[usize],
        values: &[f64],
        multipliers: &[usize],
    ) -> Result<Self> {
        let pattern = SymbolicSparseColMatRef::<usize>::new_checked(n, n, col_ptr, None, row_idx);
        let a = SparseColMatRef::<usize, f64>::new(pattern, values);
        let relations = relations(a, multipliers);
        let a = stiffened(a, &relations);
        let failed = |e| PyrucastError::Message(format!("solve: LDLt could not be set up: {e:?}"));
        let (order, rank) = elimination_order(a.symbolic(), &relations).map_err(failed)?;
        let symbolic = factorize_symbolic_cholesky(
            a.symbolic(),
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
            relations,
        };
        let scratch = out
            .symbolic
            .factorize_numeric_intranode_lblt_scratch::<f64>(par, Default::default());
        out.symbolic.factorize_numeric_intranode_lblt(
            &mut out.values,
            &mut out.subdiag,
            &mut out.pivots,
            &mut out.pivots_inv,
            a.as_ref(),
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
    fn solve_in_place_with_conj(&self, conj: Conj, mut x: MatMut<'_, f64>) {
        for relation in &self.relations {
            for mut b in x.as_mut().col_iter_mut() {
                let g = b[relation.multiplier];
                for &(i, c) in &relation.terms {
                    b[i] += relation.stiffness * c * g;
                }
            }
        }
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

/// A relation `C·u = g`: the row of a multiplier, whose diagonal is zero.
struct Relation {
    multiplier: usize,
    /// `(unknown, coefficient)`, by unknown, those without stiffness included.
    terms: Vec<(usize, f64)>,
    /// `γ`, the stiffness the relation gives the unknowns it binds: see
    /// [`relation_stiffness`] and [`stiffened`].
    stiffness: f64,
}

/// The relations of `a`, whose multipliers are named by the caller: an unknown
/// without stiffness has a zero diagonal too, so the values cannot tell. One
/// that binds nothing is left out, and leaves the matrix singular.
fn relations(a: SparseColMatRef<'_, usize, f64>, multipliers: &[usize]) -> Vec<Relation> {
    let column = |j: usize| std::iter::zip(a.row_idx_of_col(j), a.val_of_col(j));
    let mut diagonal: Vec<f64> = (0..a.ncols())
        .map(|j| column(j).filter(|&(i, _)| i == j).map(|(_, v)| v).sum())
        .collect();
    // An unknown without stiffness is measured against the stiffest one.
    let stiffest = diagonal.iter().fold(0.0_f64, |m, d| m.max(d.abs()));
    let stand_in = if stiffest > 0.0 { stiffest } else { 1.0 };
    for d in diagonal.iter_mut().filter(|d| **d == 0.0) {
        *d = stand_in;
    }
    multipliers
        .iter()
        .filter_map(|&multiplier| {
            let terms: Vec<(usize, f64)> = column(multiplier)
                .filter(|&(_, &c)| c != 0.0)
                .map(|(i, &c)| (i, c))
                .collect();
            (!terms.is_empty()).then(|| Relation {
                multiplier,
                stiffness: relation_stiffness(&terms, &diagonal),
                terms,
            })
        })
        .collect()
}

/// The stiffness `γ` a relation gives the unknowns it binds, `d` being their
/// diagonals:
///
/// ```text
/// γ = ½ / Σ cₖ²/|dₖ|
/// ```
///
/// Over any part of the terms, `1 + γ·Σ cₖ²/dₖ` then stays between ½ and 3/2: of
/// the unknowns eliminated one after the other, none loses more than half of its
/// pivot to the relation, were it negative.
fn relation_stiffness(terms: &[(usize, f64)], diagonal: &[f64]) -> f64 {
    let size: f64 = terms.iter().map(|&(i, c)| c * c / diagonal[i].abs()).sum();
    0.5 / size
}

/// The lower triangle of `a`, each relation having stiffened the unknowns it
/// binds:
///
/// ```text
/// [ K  Cᵀ ] [ u ]   [ f ]         [ K + γCᵀC  Cᵀ ] [ u ]   [ f + γCᵀg ]
/// [ C  0  ] [ λ ] = [ g ]    →    [ C         0  ] [ λ ] = [ g        ]
/// ```
///
/// The solution is the same, since `C·u = g`, and the structure is now regular
/// by itself, even the parts that nothing but relations holds. This is what
/// splitting each multiplier into two halves comes to, once the first halves
/// are eliminated.
fn stiffened(
    a: SparseColMatRef<'_, usize, f64>,
    relations: &[Relation],
) -> SparseColMat<usize, f64> {
    let n = a.ncols();
    // Of each unknown, the relations that bind it, and its place in their terms.
    let mut bound_by = vec![Vec::new(); n];
    for relation in relations {
        for (k, &(i, _)) in relation.terms.iter().enumerate() {
            bound_by[i].push((relation, k));
        }
    }
    let mut col_ptr = Vec::with_capacity(n + 1);
    let mut row_idx = Vec::with_capacity(a.row_idx().len() / 2 + n);
    let mut values = Vec::with_capacity(a.row_idx().len() / 2 + n);
    col_ptr.push(0);
    let mut column: Vec<(usize, f64)> = Vec::new();
    for (j, bound_by) in bound_by.iter().enumerate() {
        column.clear();
        column.extend(
            std::iter::zip(a.row_idx_of_col(j), a.val_of_col(j))
                .filter(|&(i, _)| i >= j)
                .map(|(i, &v)| (i, v)),
        );
        for &(relation, k) in bound_by {
            let along = relation.stiffness * relation.terms[k].1;
            column.extend(relation.terms[k..].iter().map(|&(i, c)| (i, along * c)));
        }
        column.sort_by_key(|&(i, _)| i);
        for same_row in column.chunk_by(|a, b| a.0 == b.0) {
            row_idx.push(same_row[0].0);
            values.push(same_row.iter().map(|&(_, v)| v).sum());
        }
        col_ptr.push(row_idx.len());
    }
    let pattern = SymbolicSparseColMat::new_checked(n, n, col_ptr, None, row_idx);
    SparseColMat::new(pattern, values)
}

/// The order in which the unknowns of a [`stiffened`] matrix are eliminated, and
/// the rank of each.
///
/// It is the approximate minimum degree order, which keeps the factor small,
/// with one change: a multiplier comes right after the last unknown it binds,
/// whose elimination leaves it a diagonal. Left alone, it has so few neighbours
/// that it would come first, on its zero.
fn elimination_order(
    pattern: SymbolicSparseColMatRef<'_, usize>,
    relations: &[Relation],
) -> std::result::Result<(Vec<usize>, Vec<usize>), FaerError> {
    let n = pattern.ncols();
    let (mut order, mut rank) = (vec![0; n], vec![0; n]);
    let scratch = amd::order_scratch::<usize>(n, pattern.row_idx().len());
    amd::order(
        &mut order,
        &mut rank,
        pattern,
        Default::default(),
        MemStack::new(&mut MemBuffer::new(scratch)),
    )?;
    let mut followers = vec![Vec::new(); n];
    let mut is_multiplier = vec![false; n];
    for relation in relations {
        let last = relation.terms.iter().map(|&(i, _)| rank[i]).max();
        followers[last.expect("a relation has terms")].push(relation.multiplier);
        is_multiplier[relation.multiplier] = true;
    }
    let minimum_degree = std::mem::take(&mut order);
    for (&j, followers) in std::iter::zip(&minimum_degree, &followers) {
        if !is_multiplier[j] {
            order.push(j);
            order.extend(followers);
        }
    }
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

    /// The symmetric matrix of `stiffness`, bordered by one multiplier per
    /// relation, given by its `(unknown, coefficient)` terms.
    fn bordered(stiffness: &DMatrix<f64>, relations: &[Vec<(usize, f64)>]) -> DMatrix<f64> {
        let unknowns = stiffness.ncols();
        let n = unknowns + relations.len();
        let mut a = stiffness.clone().resize(n, n, 0.0);
        for (r, terms) in relations.iter().enumerate() {
            for &(k, c) in terms {
                a[(unknowns + r, k)] = c;
                a[(k, unknowns + r)] = c;
            }
        }
        a
    }

    /// Factorize `a`, its unknowns from `first_multiplier` on being the
    /// multipliers, solve for a known `x`, and return the largest error.
    fn error(a: &DMatrix<f64>, first_multiplier: usize) -> f64 {
        let n = a.ncols();
        let (mut col_ptr, mut row_idx, mut values) = (vec![0], vec![], vec![]);
        for j in 0..n {
            for i in (0..n).filter(|&i| a[(i, j)] != 0.0) {
                row_idx.push(i);
                values.push(a[(i, j)]);
            }
            col_ptr.push(row_idx.len());
        }
        let multipliers: Vec<usize> = (first_multiplier..n).collect();
        let ldlt = SparseLdlt::new(n, &col_ptr, &row_idx, &values, &multipliers).unwrap();
        let x = DVector::from_fn(n, |i, _| (i as f64).sin() + 2.0);
        let mut got = a * &x;
        ldlt.solve_in_place(MatMut::from_column_major_slice_mut(
            got.as_mut_slice(),
            n,
            1,
        ));
        (got - x).amax()
    }

    /// Couple `i` and `j` by a spring of stiffness 1.
    fn add_spring(k: &mut DMatrix<f64>, i: usize, j: usize) {
        k[(i, i)] += 1.0;
        k[(j, j)] += 1.0;
        k[(i, j)] -= 1.0;
        k[(j, i)] -= 1.0;
    }

    /// A chain of springs nothing holds, then relations binding several
    /// unknowns each and sharing some: each multiplier needs one to itself.
    #[test]
    fn relations_sharing_their_unknowns_find_their_pivots() {
        let springs = 40;
        let mut k = DMatrix::zeros(springs, springs);
        for i in 0..springs - 1 {
            add_spring(&mut k, i, i + 1);
        }
        let relations = [
            vec![(0, 1.0), (39, -1.0)],
            vec![(0, 1.0), (20, 1.0), (39, 1.0)],
            vec![(19, 2.0), (20, -1.0)],
            vec![(7, 1.0)],
        ];
        let e = error(&bordered(&k, &relations), springs);
        assert!(e < 1e-10, "{e:e}");
    }

    /// Two chains of springs. A relation of four terms, two of them on the first
    /// chain, which is clamped, is all that holds the second one: wherever it
    /// does, the chain is not free to move when it is eliminated. One of the
    /// coefficients is small: nothing is divided by it.
    #[test]
    fn a_part_held_by_one_relation_finds_its_pivots() {
        let half = 30;
        let mut k = DMatrix::zeros(2 * half, 2 * half);
        for i in (0..half - 1).chain(half..2 * half - 1) {
            add_spring(&mut k, i, i + 1);
        }
        for held in 0..half {
            let relations = [
                vec![(0, 1.0)],
                vec![
                    (half + held, 1.0),
                    (half + (held + 7) % half, 1e-6),
                    (10, -0.4),
                    (11, -0.6),
                ],
            ];
            let e = error(&bordered(&k, &relations), 2 * half);
            assert!(e < 1e-9, "held at {held}: {e:e}");
        }
    }

    /// Unknowns without stiffness, held by relations only: their diagonal is
    /// zero like that of a multiplier, and their terms count all the same, in
    /// the matrix and in the right-hand side.
    #[test]
    fn unknowns_without_stiffness_keep_their_place_in_the_relations() {
        let one_reference = [vec![(0, 1.0), (1, -1.0)], vec![(1, 1.0)]];
        let two_references = [
            vec![(0, 1.0), (1, -1.0), (2, 1.0)],
            vec![(1, 1.0)],
            vec![(2, 1.0)],
        ];
        for relations in [&one_reference[..], &two_references[..]] {
            // The first unknown alone is stiff.
            let mut k = DMatrix::zeros(relations.len(), relations.len());
            k[(0, 0)] = 1.0;
            let e = error(&bordered(&k, relations), relations.len());
            assert!(e < 1e-14, "{} references: {e:e}", relations.len() - 1);
        }
    }

    /// A grid whose diagonal is negative, as a stiffness minus `ω²` times a mass
    /// makes it, its nodes tied two by two: a relation takes no unknown its
    /// pivot away.
    #[test]
    fn relations_on_a_negative_diagonal_leave_the_pivots() {
        let side = 12;
        for shift in [4.7, 6.1, 9.0] {
            let mut k = DMatrix::from_diagonal_element(side * side, side * side, -shift);
            for (x, y) in (0..side).flat_map(|y| (0..side).map(move |x| (x, y))) {
                let i = x + side * y;
                if x + 1 < side {
                    add_spring(&mut k, i, i + 1);
                }
                if y + 1 < side {
                    add_spring(&mut k, i, i + side);
                }
            }
            let relations: Vec<_> = (0..side)
                .map(|y| vec![(side * y, 1.0), (side * y + side - 1, -1.0)])
                .collect();
            let e = error(&bordered(&k, &relations), side * side);
            assert!(e < 1e-11, "shift {shift}: {e:e}");
        }
    }

    /// Two zero diagonals coupled to each other only: no order gives either a
    /// pivot of its own, a 2×2 block does.
    #[test]
    fn two_coupled_zero_diagonals_make_one_pivot() {
        let e = error(&DMatrix::from_row_slice(2, 2, &[0.0, 3.0, 3.0, 0.0]), 2);
        assert!(e < 1e-14, "{e:e}");
    }
}
