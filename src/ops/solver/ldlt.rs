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
    ///
    /// The error is a lack of memory. A zero pivot is not reported here: it shows
    /// in the solution, as non-finite values.
    pub(super) fn new(
        n: usize,
        col_ptr: &[usize],
        row_idx: &[usize],
        values: &[f64],
        multipliers: &[usize],
    ) -> Result<Self, FaerError> {
        let pattern = SymbolicSparseColMatRef::<usize>::new_checked(n, n, col_ptr, None, row_idx);
        let a = SparseColMatRef::<usize, f64>::new(pattern, values);
        let relations = relations(a, multipliers);
        let a = stiffened(a, &relations);
        let (order, rank) = elimination_order(a.symbolic(), &relations)?;
        let symbolic = factorize_symbolic_cholesky(
            a.symbolic(),
            Side::Lower,
            SymmetricOrdering::Custom(PermRef::new_checked(&order, &rank, n)),
            CholeskySymbolicParams {
                // The other kernel, column by column, searches no pivot at all.
                supernodal_flop_ratio_threshold: SupernodalThreshold::FORCE_SUPERNODAL,
                ..Default::default()
            },
        )?;

        // The factor is by far the largest array: asked for in a way that can be
        // refused, where `vec!` would end the process.
        let mut factor = Vec::new();
        factor.try_reserve_exact(symbolic.len_val())?;
        factor.resize(symbolic.len_val(), 0.0);
        let par = faer::get_global_parallelism();
        let mut out = SparseLdlt {
            values: factor,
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
            MemStack::new(&mut MemBuffer::try_new(scratch)?),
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
        for mut b in x.as_mut().col_iter_mut() {
            for relation in &self.relations {
                let along = relation.stiffness * b[relation.multiplier];
                for &(i, c) in &relation.terms {
                    b[i] += along * c;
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

/// A relation `C·u = g`: the row of a multiplier, whose diagonal is zero unless
/// the support has a compliance.
struct Relation {
    multiplier: usize,
    /// `(unknown, coefficient)`, by unknown, those without stiffness included.
    terms: Vec<(usize, f64)>,
    /// `γ`, the stiffness the relation gives the unknowns it binds: see
    /// [`relations`] and [`stiffened`]. Zero if it binds the multiplier of another
    /// relation, as an imposed reaction does.
    stiffness: f64,
}

/// The relations of `a`, whose multipliers are named by the caller: an unknown
/// without stiffness has a zero diagonal too, so the values cannot tell.
///
/// With `d` the diagonals and `nₖ` the number of relations that bind unknown `k`,
/// a relation gives the unknowns it binds the stiffness
///
/// ```text
/// γ = ½ / Σ nₖ·cₖ²/|dₖ|
/// ```
///
/// All the relations together, `Σ γ·CᵀC`, then never exceed half of `|d|`:
///
/// ```text
/// Σ γ·(Σ cₖ·xₖ)²  ≤  Σ γ·(Σ nₖ·cₖ²/|dₖ|)·(Σ |dₖ|·xₖ²/nₖ)  =  ½ Σ |dₖ|·xₖ²
/// ```
///
/// They strengthen a structure without taking a pivot away, even a negative one.
fn relations(a: SparseColMatRef<'_, usize, f64>, multipliers: &[usize]) -> Vec<Relation> {
    let column = |j: usize| std::iter::zip(a.row_idx_of_col(j), a.val_of_col(j));
    let mut diagonal: Vec<f64> = (0..a.ncols())
        .map(|j| {
            column(j)
                .filter(|&(i, _)| i == j)
                .map(|(_, v)| v.abs())
                .sum()
        })
        .collect();
    // An unknown without stiffness is measured against the stiffest one.
    let stiffest = diagonal.iter().copied().fold(0.0, f64::max);
    let stand_in = if stiffest > 0.0 { stiffest } else { 1.0 };
    for d in diagonal.iter_mut().filter(|d| **d == 0.0) {
        *d = stand_in;
    }
    let mut is_multiplier = vec![false; a.ncols()];
    for &j in multipliers {
        is_multiplier[j] = true;
    }
    let mut relations = Vec::with_capacity(multipliers.len());
    let mut bound_by = vec![0.0; a.ncols()];
    for &multiplier in multipliers {
        let terms: Vec<(usize, f64)> = column(multiplier)
            .filter(|&(_, &c)| c != 0.0)
            .map(|(i, &c)| (i, c))
            .collect();
        for &(i, _) in &terms {
            bound_by[i] += 1.0;
        }
        relations.push(Relation {
            multiplier,
            terms,
            stiffness: 0.0,
        });
    }
    for relation in &mut relations {
        let size: f64 = (relation.terms.iter())
            .map(|&(i, c)| bound_by[i] * c * c / diagonal[i])
            .sum();
        // Its own diagonal, the compliance of a support, is not another's.
        let mut others = (relation.terms.iter()).filter(|&&(i, _)| i != relation.multiplier);
        if size > 0.0 && others.all(|&(i, _)| !is_multiplier[i]) {
            relation.stiffness = 0.5 / size;
        }
    }
    relations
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
    // For each unknown, the relations that stiffen it: their terms from that
    // unknown on, and the factor that multiplies them.
    let mut bound_by = vec![Vec::new(); n];
    for relation in relations {
        for (k, &(i, c)) in relation.terms.iter().enumerate() {
            bound_by[i].push((&relation.terms[k..], relation.stiffness * c));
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
        for &(terms, along) in bound_by {
            column.extend(terms.iter().map(|&(i, c)| (i, along * c)));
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
/// that it would come first, on its zero. A relation that binds another
/// multiplier waits for it, after everything else.
fn elimination_order(
    pattern: SymbolicSparseColMatRef<'_, usize>,
    relations: &[Relation],
) -> Result<(Vec<usize>, Vec<usize>), FaerError> {
    let n = pattern.ncols();
    let (mut order, mut rank) = (vec![0; n], vec![0; n]);
    let scratch = amd::order_scratch::<usize>(n, pattern.row_idx().len());
    amd::order(
        &mut order,
        &mut rank,
        pattern,
        Default::default(),
        MemStack::new(&mut MemBuffer::try_new(scratch)?),
    )?;
    // An unknown keeps its rank, a multiplier follows the last unknown it binds.
    let mut place: Vec<(usize, bool)> = rank.iter().map(|&r| (r, false)).collect();
    for relation in relations {
        let bound = (relation.terms.iter()).filter(|&&(i, _)| i != relation.multiplier);
        let last = match bound.map(|&(i, _)| rank[i]).max() {
            Some(last) if relation.stiffness > 0.0 => last,
            _ => n,
        };
        place[relation.multiplier] = (last, true);
    }
    order.sort_by_key(|&j| place[j]);
    for (r, &j) in order.iter().enumerate() {
        rank[j] = r;
    }
    Ok((order, rank))
}

#[cfg(test)]
mod tests {
    use super::super::lu::{factorize_csr, SolveMethod};
    use super::super::singular::Unknowns;
    use super::super::SolveOptions;
    use crate::atoms::NodeId;
    use crate::containers::matrix::dof_key;
    use crate::models::MULTIPLIER;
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

    /// Factorize `a`, its unknowns from `first_multiplier` on being named as
    /// multipliers, solve for a known `x`, and return the largest error.
    fn error(a: &DMatrix<f64>, first_multiplier: usize) -> f64 {
        let n = a.ncols();
        // By rows or by columns, the arrays of a symmetric matrix are the same.
        let (mut offsets, mut indices, mut values) = (vec![0], vec![], vec![]);
        for j in 0..n {
            for i in (0..n).filter(|&i| a[(i, j)] != 0.0) {
                indices.push(i);
                values.push(a[(i, j)]);
            }
            offsets.push(indices.len());
        }
        // The name alone is read: any node will do.
        let unknowns = Unknowns {
            vars: &["u".into(), MULTIPLIER.into()],
            keys: &(0..n)
                .map(|i| dof_key(NodeId(0), u32::from(i >= first_multiplier)))
                .collect::<Vec<_>>(),
        };
        let options = SolveOptions {
            method: SolveMethod::Ldlt,
            ..Default::default()
        };
        let ldlt =
            factorize_csr(n, &offsets, &indices, &values, true, &unknowns, &options).unwrap();
        let x = DVector::from_fn(n, |i, _| (i as f64).sin() + 2.0);
        (DVector::from_vec(ldlt.solve_vec((a * &x).as_slice())) - x).amax()
    }

    /// Couple `i` and `j` by a spring of stiffness 1.
    fn add_spring(k: &mut DMatrix<f64>, i: usize, j: usize) {
        k[(i, i)] += 1.0;
        k[(j, j)] += 1.0;
        k[(i, j)] -= 1.0;
        k[(j, i)] -= 1.0;
    }

    /// A grid of springs minus `shift` on the diagonal, as a stiffness minus `ω²`
    /// times a mass.
    fn grid(side: usize, shift: f64) -> DMatrix<f64> {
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
        k
    }

    /// Two grids of springs, one clamped. One relation is all that holds the
    /// other, by a node in its middle: it stiffens that node, or the grid would be
    /// free to move when it is eliminated, several blocks of columns before the
    /// relation. One of its terms is on an unknown without stiffness, held by a
    /// relation too.
    #[test]
    fn a_part_held_by_one_relation_finds_its_pivots() {
        let (side, part) = (10, 100);
        let flat = 2 * part;
        let mut k = DMatrix::zeros(flat + 1, flat + 1);
        for from in [0, part] {
            k.view_mut((from, from), (part, part))
                .copy_from(&grid(side, 0.0));
        }
        let middle = side / 2 * (side + 1);
        let relations = [
            vec![(0, 1.0)],
            vec![(flat, 1.0)],
            vec![
                (part + middle, 1.0),
                (middle, -0.4),
                (middle + 1, -0.6),
                (flat, 1.0),
            ],
        ];
        let e = error(&bordered(&k, &relations), flat + 1);
        assert!(e < 1e-11, "{e:e}");
    }

    /// A grid whose diagonal is negative on the edges and positive inside, by the
    /// same amount. Relations tie an edge to the inside: the two diagonals count by
    /// their magnitude, since their sum would be zero.
    #[test]
    fn a_relation_may_bind_diagonals_of_opposite_signs() {
        let side = 12;
        let relations: Vec<_> = (0..side)
            .map(|y| vec![(side * y, 1.0), (side * y + side / 2, -1.0)])
            .collect();
        let e = error(&bordered(&grid(side, 3.5), &relations), side * side);
        assert!(e < 1e-11, "{e:e}");
    }

    /// A grid whose diagonal is negative, carrying point masses tied to four of its
    /// nodes each: what the relations of one mass add up to leaves it a pivot. A
    /// mass has the diagonal of the nodes, so that its four relations would cancel
    /// it exactly if each were counted alone.
    #[test]
    fn relations_sharing_an_unknown_share_its_diagonal() {
        let side = 12;
        let carriers = [26, 41, 78, 90];
        let masses = side * side..side * side + carriers.len();
        for shift in [4.7, 6.1, 9.0] {
            let mut k = grid(side, shift).resize(masses.end, masses.end, 0.0);
            let mut relations = Vec::new();
            for (mass, node) in std::iter::zip(masses.clone(), carriers) {
                k[(mass, mass)] = 4.0 - shift;
                for tied in [node, node + 2, node + 13, node + 25] {
                    relations.push(vec![(mass, 1.0), (tied, -1.0)]);
                }
            }
            let e = error(&bordered(&k, &relations), masses.end);
            assert!(e < 1e-11, "shift {shift}: {e:e}");
        }
    }

    /// A chain clamped at one end. The reaction of a second support is imposed by
    /// a relation on its multiplier, and a third support gives way under load: its
    /// multiplier is among its own terms.
    #[test]
    fn a_relation_may_bind_a_multiplier() {
        let springs = 40;
        let mut k = DMatrix::zeros(springs, springs);
        for i in 0..springs - 1 {
            add_spring(&mut k, i, i + 1);
        }
        let relations = [
            vec![(springs + 1, 1.0)],
            vec![(25, 1.0)],
            vec![(0, 1.0)],
            vec![(39, 1.0), (springs + 3, -0.5)],
        ];
        let e = error(&bordered(&k, &relations), springs);
        assert!(e < 1e-11, "{e:e}");
    }
}
