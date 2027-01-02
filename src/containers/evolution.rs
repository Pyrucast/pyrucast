//! Evolution — a value tabulated against named variables, with linear
//! interpolation.
//!
//! An *evolution* associates a series of **values** to one or several
//! **variables** (often time, but not necessarily) and interpolates linearly
//! between the tabulated samples. The values of one table are all **numbers**
//! (one quantity, a *law*), all **node sub-fields** ([`SubNodeField`]) or all
//! **element sub-fields** ([`SubElementField`]) — see [`Values`].
//!
//! Hierarchy mirroring [`crate::containers::node_field`] /
//! [`crate::containers::element_field`]:
//!
//! - [`SubEvolution`] — one **table**: a sorted list of abscissas plus the
//!   matching [`Values`].
//! - [`Evolution`] — aggregate of [`SubEvolution`] (just as a [`NodeField`]
//!   aggregates [`SubNodeField`]s). Interpolating it concatenates the results
//!   of its curves: a `Vec<f64>`, a [`NodeField`] or an [`ElementField`].
//!
//! # One operation, three outputs
//!
//! At every point g the interpolation gives `output(g) = F(x(g), g)`: the input
//! `x` is either values constant in space ([`Input::Uniform`]) or a field
//! ([`Input::Field`]), and in both forms each curve reads its variables **by
//! name** — its [`abscissa_types`](SubEvolution::abscissa_types), always
//! present (`absc1`, `absc2`, … by default). The output is defined where both
//! the input and the curve are: uniform values everywhere, a law on its
//! [`support`](SubEvolution::support) (or everywhere without one), a table of
//! fields on its fields' support. The kind of output names the function:
//! [`interpolate_scalars`](Evolution::interpolate_scalars),
//! [`interpolate_node_field`](Evolution::interpolate_node_field),
//! [`interpolate_element_field`](Evolution::interpolate_element_field).
//!
//! # Out-of-range policy
//!
//! Each [`SubEvolution`] carries an [`OutOfRange`] policy (default
//! [`OutOfRange::Error`]) that decides what happens when the requested
//! abscissa falls outside its tabulated range — for a table that is not a full
//! grid, outside the convex hull of its samples. An [`Evolution`] holds no
//! policy of its own: each of its curves applies its own. The interpolation
//! call may **override** it for a single query.
//!
//! # Example
//!
//! ```
//! use pyrucast::containers::evolution::{OutOfRange, SubEvolution};
//!
//! // A scalar X→Y curve: 0→10, 1→20, its variable named `absc1` by default.
//! let se = SubEvolution::from_scalars(vec![(0.0, 10.0), (1.0, 20.0)], OutOfRange::Error)?;
//! assert_eq!(se.interpolate_scalar(&[("absc1", 0.5)], None)?, 15.0);
//! // Out of range with the default Error policy → error; Clamp → endpoint.
//! assert!(se.interpolate_scalar(&[("absc1", 2.0)], None).is_err());
//! assert_eq!(se.interpolate_scalar(&[("absc1", 2.0)], Some(OutOfRange::Clamp))?, 20.0);
//! # Ok::<(), pyrucast::PyrucastError>(())
//! ```

use crate::aggregate::Aggregate;
use crate::containers::element_field::{ElementField, SubElementField};
use crate::containers::field::SubField;
use crate::containers::finite_element_space::{FiniteElementSpace, SubFiniteElementSpace};
use crate::containers::node_field::{NodeField, SubNodeField};
use crate::containers::simplices::{Cloud, Simplices};
use crate::coords::{ensure_same_coords, Coords};
use crate::error::{PyrucastError, Result};
use crate::handle::{Handle, ReadGuard};
use crate::parallel::*;
use serde::{Deserialize, Serialize};
use std::fmt;

/// One labelled `(abscissa, value)` curve per zone — the input of a scalar
/// X-Y plot ([`Evolution::scalar_series_set`]).
///
/// ```
/// # use pyrucast::containers::evolution::{Evolution, OutOfRange, ScalarSeriesSet};
/// // What an X-Y plot consumes: one labelled series per zone.
/// let e = Evolution::from_scalars(vec![(0.0, 20.0), (1.0, 120.0)], OutOfRange::Clamp)?;
/// let series: ScalarSeriesSet = e.scalar_series_set()?;
/// assert_eq!(series.len(), 1);
/// # Ok::<(), pyrucast::PyrucastError>(())
/// ```
pub type ScalarSeriesSet = Vec<(String, Vec<(f64, f64)>)>;

// ─── OutOfRange policy ──────────────────────────────────────────────────────

/// What an interpolation does when the requested abscissa falls **outside**
/// the tabulated `[x_min, x_max]` range.
///
/// A table of several variables on a full grid applies it to each variable in
/// turn. Any other table applies it outside the convex hull of its samples, and
/// refuses [`Extrapolate`](Self::Extrapolate): beyond scattered samples, the
/// value would jump from one point to the next.
///
/// ```
/// # use pyrucast::containers::evolution::{OutOfRange, SubEvolution};
/// # let c = SubEvolution::from_scalars(vec![(0.0, 20.0), (1.0, 120.0)], OutOfRange::Error).unwrap();
/// // Three possible answers to "and beyond the last tabulated point?"
/// let at = [("absc1", 2.0)];
/// assert!(c.interpolate_scalar(&at, Some(OutOfRange::Error)).is_err());
/// assert_eq!(c.interpolate_scalar(&at, Some(OutOfRange::Clamp))?, 120.0);
/// assert_eq!(c.interpolate_scalar(&at, Some(OutOfRange::Extrapolate))?, 220.0);
/// # Ok::<(), pyrucast::PyrucastError>(())
/// ```
#[derive(Serialize, Deserialize, Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum OutOfRange {
    /// Raise an error (the default).
    #[default]
    Error,
    /// Return the value of the nearest endpoint (no extrapolation) — on a table
    /// that is not a full grid, of the nearest point of the convex hull, each
    /// variable counted over its range. A variable more than a million ranges
    /// away is first brought back to that distance.
    Clamp,
    /// Extend linearly using the extreme segment.
    Extrapolate,
}

impl OutOfRange {
    /// The policy's canonical name.
    ///
    /// ```
    /// # use pyrucast::containers::evolution::OutOfRange;
    /// assert_eq!(OutOfRange::Extrapolate.name(), "extrapolate");
    /// ```
    pub fn name(self) -> &'static str {
        match self {
            OutOfRange::Error => "error",
            OutOfRange::Clamp => "clamp",
            OutOfRange::Extrapolate => "extrapolate",
        }
    }
}

impl crate::named::Named for OutOfRange {
    const LABEL: &'static str = "out_of_range policy";
    const VALUES: &'static [Self] = &[Self::Error, Self::Clamp, Self::Extrapolate];

    fn name(self) -> &'static str {
        OutOfRange::name(self)
    }
}

// ─── Values ─────────────────────────────────────────────────────────────────

/// The kind of the values of a table — what decides the outputs it can give.
///
/// ```
/// # use pyrucast::containers::evolution::{OutOfRange, SubEvolution, ValueKind};
/// # let c = SubEvolution::from_scalars(vec![(0.0, 20.0)], OutOfRange::Clamp).unwrap();
/// // A table is homogeneous: numbers, nodal fields or element fields, never a
/// // mixture — its type says so.
/// assert_eq!(c.kind(), ValueKind::Scalar);
/// ```
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ValueKind {
    Scalar,
    Node,
    Element,
}

impl ValueKind {
    fn label(self) -> &'static str {
        match self {
            ValueKind::Scalar => "scalar",
            ValueKind::Node => "node",
            ValueKind::Element => "element",
        }
    }
}

/// The tabulated values of a [`SubEvolution`], one per sample, all of one
/// kind: the kind is the variant, held once for the whole table.
///
/// - `Scalar` — a **law**: one quantity, named `ordinate_type`, valued at each
///   abscissa, applying at the Gauss points of `support` (`None`: wherever it is
///   handed a zone). Only a law has an ordinate and a support.
/// - `Node` / `Element` — fields on one support, with the same components,
///   **shared** with whoever else holds them, not copied.
///
/// ```
/// # use pyrucast::containers::evolution::{OutOfRange, SubEvolution, Values};
/// let young = SubEvolution::from_scalars(vec![(20.0, 210e3), (320.0, 190e3)], OutOfRange::Clamp)?
///     .with_ordinate_type("E".into())?;
/// match young.values() {
///     Values::Scalar { values, ordinate_type, support } => {
///         assert_eq!((values.as_slice(), ordinate_type.as_str()), (&[210e3, 190e3][..], "E"));
///         assert!(support.is_none());
///     }
///     Values::Node(_) | Values::Element(_) => unreachable!(),
/// }
/// # Ok::<(), pyrucast::PyrucastError>(())
/// ```
#[derive(Serialize, Deserialize, Clone)]
pub enum Values {
    /// A law: its value at each abscissa, what it gives, where it applies.
    Scalar {
        values: Vec<f64>,
        ordinate_type: String,
        support: Option<Handle<SubFiniteElementSpace>>,
    },
    /// Values on the nodes of one zone (a POI1 support), one field per sample.
    Node(Vec<Handle<SubNodeField>>),
    /// Values per `(cell, Gauss point)` of one FE subspace, one field per sample.
    Element(Vec<Handle<SubElementField>>),
}

impl Values {
    /// The kind of these values.
    ///
    /// ```
    /// # use pyrucast::containers::evolution::{OutOfRange, SubEvolution, ValueKind};
    /// let c = SubEvolution::from_scalars(vec![(0.0, 1.0)], OutOfRange::Error)?;
    /// assert_eq!(c.values().kind(), ValueKind::Scalar);
    /// # Ok::<(), pyrucast::PyrucastError>(())
    /// ```
    pub fn kind(&self) -> ValueKind {
        match self {
            Values::Scalar { .. } => ValueKind::Scalar,
            Values::Node(_) => ValueKind::Node,
            Values::Element(_) => ValueKind::Element,
        }
    }

    fn len(&self) -> usize {
        match self {
            Values::Scalar { values, .. } => values.len(),
            Values::Node(fields) => fields.len(),
            Values::Element(fields) => fields.len(),
        }
    }
}

/// What an evolution is interpolated at. Each curve reads its variables by
/// name — its abscissa types — in either form; names it does not read are
/// ignored.
///
/// ```
/// # use pyrucast::containers::evolution::{Input, OutOfRange, SubEvolution};
/// # use pyrucast::containers::element_field::SubElementField;
/// let law = SubEvolution::from_scalars(vec![(20.0, 50.0), (120.0, 30.0)], OutOfRange::Clamp)?
///     .with_abscissa_types(vec!["T".into()])?;
/// // Values constant in space: one per name, `t` ignored by a law of `T`.
/// let at: Input<'_, SubElementField> = Input::Uniform(&[("t", 2.0), ("T", 70.0)]);
/// assert!(matches!(at, Input::Uniform(_)));
/// assert_eq!(law.interpolate_scalar(&[("t", 2.0), ("T", 70.0)], None)?, 40.0);
/// # Ok::<(), pyrucast::PyrucastError>(())
/// ```
pub enum Input<'a, F> {
    /// Values constant in space, one per name.
    Uniform(&'a [(&'a str, f64)]),
    /// A field, read point by point.
    Field(&'a F),
}

/// The names of the variables of a table whose caller gives none: `absc1`,
/// `absc2`, …, `absc<dims>`.
///
/// ```
/// # use pyrucast::containers::evolution::default_abscissa_types;
/// assert_eq!(default_abscissa_types(2), ["absc1", "absc2"]);
/// ```
pub fn default_abscissa_types(dims: usize) -> Vec<String> {
    (1..=dims).map(|i| format!("absc{i}")).collect()
}

/// What a table of numbers produces when its caller does not name it.
///
/// ```
/// # use pyrucast::containers::evolution::{OutOfRange, SubEvolution, DEFAULT_ORDINATE};
/// let c = SubEvolution::from_scalars(vec![(0.0, 1.0)], OutOfRange::Error)?;
/// assert_eq!(c.ordinate_type(), Some(DEFAULT_ORDINATE));
/// # Ok::<(), pyrucast::PyrucastError>(())
/// ```
pub const DEFAULT_ORDINATE: &str = "value";

/// An abscissa: a number for a curve, a tuple of numbers for a table of
/// several variables — what the constructors take, so that one of each serves
/// both.
///
/// ```
/// # use pyrucast::containers::evolution::Abscissa;
/// assert_eq!(2.0.coordinates(), vec![2.0]);
/// assert_eq!([20.0, 0.5].coordinates(), vec![20.0, 0.5]);
/// ```
pub trait Abscissa {
    /// The coordinates of this abscissa, one per variable.
    fn coordinates(self) -> Vec<f64>;
}

impl Abscissa for f64 {
    fn coordinates(self) -> Vec<f64> {
        vec![self]
    }
}

impl Abscissa for Vec<f64> {
    fn coordinates(self) -> Vec<f64> {
        self
    }
}

impl<const N: usize> Abscissa for [f64; N] {
    fn coordinates(self) -> Vec<f64> {
        self.to_vec()
    }
}

/// The most variables a table may tabulate along. Bounds the samples one
/// query weighs in (`2^MAX_ABSCISSAS`), which is what lets the weights live on
/// the stack at every Gauss point.
///
/// ```
/// # use pyrucast::containers::evolution::{OutOfRange, SubEvolution, MAX_ABSCISSAS};
/// // One variable too many is refused at build time.
/// let too_many = vec![0.0; MAX_ABSCISSAS + 1];
/// assert!(SubEvolution::from_scalars(vec![(too_many, 1.0)], OutOfRange::Error).is_err());
/// ```
pub const MAX_ABSCISSAS: usize = 4;

/// The samples one query weighs in, with their weights — at most two per
/// variable, so at most `2^MAX_ABSCISSAS`, on the stack.
pub(super) struct Weights {
    index: [usize; 1 << MAX_ABSCISSAS],
    weight: [f64; 1 << MAX_ABSCISSAS],
    len: usize,
}

impl Weights {
    pub(super) fn new() -> Self {
        Self {
            index: [0; 1 << MAX_ABSCISSAS],
            weight: [0.0; 1 << MAX_ABSCISSAS],
            len: 0,
        }
    }

    pub(super) fn push(&mut self, index: usize, weight: f64) {
        self.index[self.len] = index;
        self.weight[self.len] = weight;
        self.len += 1;
    }

    pub(super) fn iter(&self) -> impl Iterator<Item = (usize, f64)> + '_ {
        self.index[..self.len]
            .iter()
            .copied()
            .zip(self.weight[..self.len].iter().copied())
    }
}

/// `Σ wᵢ·fᵢ` over the weighed field samples, accumulated into **one** fresh
/// buffer. Each sample is read under its own guard in turn: a field tabulated
/// at two abscissas is one handle, and `parking_lot` does not hand out a
/// second read guard on it while a writer waits. The samples were checked at
/// construction to share their support and components, and nothing rewrites
/// a sub-field's components in place, so the rows line up.
fn blend<F>(fields: &[Handle<F>], weights: &Weights) -> F
where
    F: SubField + Clone,
{
    let mut terms = weights.iter();
    let (first, w0) = terms.next().expect("a query weighs in at least one sample");
    let mut out = fields[first].read().map_all(|v| v * w0);
    for (i, w) in terms {
        // `out += w·fᵢ`, in parallel blocks; each entry written once, so the
        // result does not depend on the thread count.
        out.values_mut()
            .par_iter_mut()
            .zip(fields[i].read().values().par_iter())
            .with_min_len(MIN_PARALLEL_LEN)
            .for_each(|(d, s)| *d += w * s);
    }
    out
}

/// The abscissas of a set of samples, checked and sorted.
struct Sorted {
    /// `dims` numbers per sample.
    flat: Vec<f64>,
    dims: usize,
    /// Whether the samples fill a full grid.
    grid: bool,
    /// The order in which to take the values of the samples.
    order: Vec<usize>,
}

fn sort_abscissas(abscissas: Vec<Vec<f64>>, out_of_range: OutOfRange) -> Result<Sorted> {
    if abscissas.is_empty() {
        return Err(PyrucastError::Message(
            "SubEvolution requires at least one sample".into(),
        ));
    }
    let dims = abscissas[0].len();
    if dims == 0 || dims > MAX_ABSCISSAS {
        return Err(PyrucastError::Message(format!(
            "SubEvolution: an abscissa has between 1 and {MAX_ABSCISSAS} variables, not {dims}"
        )));
    }
    for x in &abscissas {
        if x.len() != dims {
            return Err(PyrucastError::Message(format!(
                "SubEvolution: every abscissa must have {dims} variable(s) like the first, \
                 one has {}",
                x.len()
            )));
        }
        if x.iter().any(|c| c.is_nan()) {
            return Err(PyrucastError::Message("SubEvolution: NaN abscissa".into()));
        }
    }
    // Lexicographic order: what groups a table by its first variable, then by
    // the second within each group, and so on.
    let mut order: Vec<usize> = (0..abscissas.len()).collect();
    order.sort_by(|&a, &b| {
        abscissas[a]
            .iter()
            .zip(&abscissas[b])
            .map(|(x, y)| x.partial_cmp(y).expect("non-NaN abscissas"))
            .find(|o| o.is_ne())
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    for w in order.windows(2) {
        if abscissas[w[0]] == abscissas[w[1]] {
            return Err(PyrucastError::Message(format!(
                "SubEvolution: duplicate abscissa {:?}",
                abscissas[w[0]]
            )));
        }
    }
    let flat: Vec<f64> = order
        .iter()
        .flat_map(|&i| abscissas[i].iter().copied())
        .collect();
    // No sample is given twice: as many as there are combinations of the
    // tabulated values, they are all the combinations.
    let tabulated: Vec<Vec<f64>> = (0..dims)
        .map(|l| {
            let mut values: Vec<f64> = abscissas.iter().map(|x| x[l]).collect();
            values.sort_by(f64::total_cmp);
            values.dedup();
            values
        })
        .collect();
    let combinations = tabulated
        .iter()
        .map(Vec::len)
        .fold(1, usize::saturating_mul);
    let grid = combinations == order.len();
    if !grid {
        if out_of_range == OutOfRange::Extrapolate {
            return Err(extrapolate_err());
        }
        if let Some(l) = (0..dims).find(|&l| {
            let values = &tabulated[l];
            !(values[values.len() - 1] - values[0]).is_finite()
        }) {
            return Err(PyrucastError::Message(format!(
                "SubEvolution: variable {} spans an infinite range, in a table that is not a \
                 full grid",
                l + 1
            )));
        }
        if Cloud::new(&flat, &default_abscissa_types(dims)).is_flat() {
            return Err(PyrucastError::Message(format!(
                "SubEvolution: the {} sample(s) of this table of {dims} variables are aligned, \
                 or in one plane — add samples outside that line or plane, or tabulate \
                 fewer variables",
                order.len()
            )));
        }
    }
    Ok(Sorted {
        flat,
        dims,
        grid,
        order,
    })
}

/// Verify that every field sample shares the first one's support and
/// component names — read once each, one guard at a time.
fn check_same_layout<F: SubField>(fields: &[Handle<F>], what: &str) -> Result<()> {
    let (support, components) = {
        let f0 = fields[0].read();
        (f0.support(), f0.components().to_vec())
    };
    for h in &fields[1..] {
        let f = h.read();
        if !f.support().same_object(&support) || f.components() != components.as_slice() {
            return Err(PyrucastError::Message(format!(
                "SubEvolution: {what} values must share the same support and components"
            )));
        }
    }
    Ok(())
}

/// Refuse a name given twice in uniform values.
fn check_unique(x: &[(&str, f64)]) -> Result<()> {
    for (i, (name, _)) in x.iter().enumerate() {
        if x[..i].iter().any(|(other, _)| other == name) {
            return Err(PyrucastError::Message(format!(
                "evolution: '{name}' is given twice"
            )));
        }
    }
    Ok(())
}

/// The names an input gives, quoted, for an error message.
fn quoted<'a>(names: impl Iterator<Item = &'a str>) -> String {
    let list: Vec<String> = names.map(|n| format!("'{n}'")).collect();
    if list.is_empty() {
        "nothing".into()
    } else {
        list.join(", ")
    }
}

fn two_curves_err(component: &str, place: &str) -> PyrucastError {
    PyrucastError::Message(format!(
        "evolution: two curves give the component '{component}' on {place} — give them \
         different supports, or drop one"
    ))
}

fn extrapolate_err() -> PyrucastError {
    PyrucastError::Message(
        "evolution: a table that is not a full grid is not extrapolated — use the policy \
         'clamp', or add samples"
            .into(),
    )
}

fn field_at_field_err() -> PyrucastError {
    PyrucastError::Message(
        "evolution: a field-valued evolution is interpolated at uniform values, not at a field"
            .into(),
    )
}

// ─── SubEvolution ───────────────────────────────────────────────────────────

/// One tabulated function: abscissas and the matching [`Values`].
///
/// A tabulated map `f : ℝᵐ → ℝⁿ`: a **curve** when each abscissa is a number
/// (`m = 1`, sorted, strictly increasing), a **table** when it is a tuple of
/// `m` numbers. The samples of a table are read in one of two ways, neither of
/// which depends on their order or on that of the variables, once named:
///
/// - on a **full grid** — every combination of the values tabulated for each
///   variable — the interpolation is multilinear;
/// - **any other** samples are joined into triangles (tetrahedra for three
///   variables, and so on), which fill the convex hull of the samples, and the
///   interpolation is linear in each. Samples need no arrangement, but must not
///   be aligned. Those too close or too nearly aligned for rounding to tell
///   apart are refused when the table is read.
///
/// Every variable has a name, and a table of numbers names what it gives: see
/// [`abscissa_types`](Self::abscissa_types) and
/// [`ordinate_type`](Self::ordinate_type).
///
/// ```
/// # use pyrucast::containers::evolution::{OutOfRange, SubEvolution};
/// // A temperature rising from 20 to 120 in one time unit.
/// let c = SubEvolution::from_scalars(vec![(0.0, 20.0), (1.0, 120.0)], OutOfRange::Clamp)?
///     .with_abscissa_types(vec!["t".into()])?;
/// assert_eq!(c.len(), 2);
/// assert_eq!(c.interpolate_scalar(&[("t", 0.5)], None)?, 70.0);
/// # Ok::<(), pyrucast::PyrucastError>(())
/// ```
#[derive(Serialize, Deserialize, Clone)]
pub struct SubEvolution {
    /// The samples' abscissas, `dims` per sample, the samples in lexicographic
    /// order of their abscissa tuples — for a curve, its abscissas, strictly
    /// increasing.
    abscissas: Vec<f64>,
    /// How many variables each abscissa has: 1 for a curve, more for a table.
    dims: usize,
    /// Whether the samples fill a full grid, read variable after variable; a
    /// curve always does. Other samples are read through [`Simplices`].
    grid: bool,
    /// The name of each variable — what a curve reads from its input. Never
    /// empty: one per variable.
    abscissa_type: Vec<String>,
    /// Out-of-range policy used when this curve is interpolated directly.
    out_of_range: OutOfRange,
    /// The tabulated values, one per sample, all of one kind.
    values: Values,
}

impl SubEvolution {
    /// Build a law from `(abscissa, number)` samples — the abscissa a number
    /// for a curve, a tuple (`[f64; m]` or `Vec<f64>`) for a table of `m`
    /// variables. The samples are sorted; the variables are named
    /// [`default_abscissa_types`], the ordinate [`DEFAULT_ORDINATE`], and the
    /// law has no support.
    ///
    /// Errors: no sample, a `NaN` abscissa, the same abscissa twice, abscissas
    /// of different lengths, or more than [`MAX_ABSCISSAS`] variables; and, for
    /// a table that is not a full grid, samples that are aligned (or in one
    /// plane, for three variables), a variable whose range is infinite, or the
    /// policy [`OutOfRange::Extrapolate`].
    ///
    /// ```
    /// # use pyrucast::containers::evolution::{OutOfRange, SubEvolution};
    /// // The samples are **sorted** at build time: giving them out of order is
    /// // legal, giving them twice at the same abscissa is not.
    /// let c = SubEvolution::from_scalars(vec![(1.0, 120.0), (0.0, 20.0)], OutOfRange::Clamp)?;
    /// assert_eq!(c.abscissas(), &[0.0, 1.0]);
    /// assert!(SubEvolution::from_scalars(vec![(0.0, 1.0), (0.0, 2.0)], OutOfRange::Error).is_err());
    /// // A table of two variables, not a full grid: two values of the second
    /// // at the first's 20, three at its 500.
    /// let t = SubEvolution::from_scalars(
    ///     vec![([20.0, 0.0], 300.0), ([20.0, 1.0], 450.0),
    ///          ([500.0, 0.0], 200.0), ([500.0, 0.5], 260.0), ([500.0, 1.0], 320.0)],
    ///     OutOfRange::Error)?;
    /// assert_eq!((t.dims(), t.len()), (2, 5));
    /// assert_eq!(t.abscissa_types(), ["absc1", "absc2"]);
    /// # Ok::<(), pyrucast::PyrucastError>(())
    /// ```
    pub fn from_scalars<A: Abscissa>(
        samples: Vec<(A, f64)>,
        out_of_range: OutOfRange,
    ) -> Result<Self> {
        let (xs, vs): (Vec<Vec<f64>>, Vec<f64>) = samples
            .into_iter()
            .map(|(x, v)| (x.coordinates(), v))
            .unzip();
        let sorted = sort_abscissas(xs, out_of_range)?;
        Ok(SubEvolution {
            abscissa_type: default_abscissa_types(sorted.dims),
            abscissas: sorted.flat,
            dims: sorted.dims,
            grid: sorted.grid,
            out_of_range,
            values: Values::Scalar {
                values: sorted.order.iter().map(|&i| vs[i]).collect(),
                ordinate_type: DEFAULT_ORDINATE.into(),
                support: None,
            },
        })
    }

    /// Build a table of node sub-fields, **shared** with the caller, not copied.
    /// The samples are sorted, the variables named [`default_abscissa_types`].
    ///
    /// Errors: as [`from_scalars`](Self::from_scalars), and fields on different
    /// supports or with different components.
    ///
    /// ```
    /// # use pyrucast::aggregate::Aggregate;
    /// # use pyrucast::atoms::Node;
    /// # use pyrucast::containers::evolution::{Input, OutOfRange, SubEvolution};
    /// # use pyrucast::containers::node_field::SubNodeField;
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # use pyrucast::ops::mesh;
    /// # let coords = Handle::new(Coords::new(1).unwrap());
    /// # let n = Node::create_in(coords.clone(), &[0.0]).unwrap();
    /// # let support = mesh::poi1_from_nodes(&[n.clone()]).unwrap().get(0).unwrap();
    /// let cold = Handle::new(SubNodeField::from_values(&support, vec!["T".into()], vec![20.0])?);
    /// let hot = Handle::new(SubNodeField::from_values(&support, vec!["T".into()], vec![120.0])?);
    /// let e = SubEvolution::from_node_fields(vec![(0.0, cold), (1.0, hot)], OutOfRange::Error)?;
    /// let mid = e.interpolate_node_field(Input::Uniform(&[("absc1", 0.5)]), None)?;
    /// assert_eq!(mid.get(0, 0)?, 70.0);
    /// # Ok::<(), pyrucast::PyrucastError>(())
    /// ```
    pub fn from_node_fields<A: Abscissa>(
        samples: Vec<(A, Handle<SubNodeField>)>,
        out_of_range: OutOfRange,
    ) -> Result<Self> {
        let (xs, fs): (Vec<Vec<f64>>, Vec<Handle<SubNodeField>>) = samples
            .into_iter()
            .map(|(x, f)| (x.coordinates(), f))
            .unzip();
        let sorted = sort_abscissas(xs, out_of_range)?;
        let fields: Vec<Handle<SubNodeField>> =
            sorted.order.iter().map(|&i| fs[i].clone()).collect();
        check_same_layout(&fields, "node")?;
        Ok(SubEvolution {
            abscissa_type: default_abscissa_types(sorted.dims),
            abscissas: sorted.flat,
            dims: sorted.dims,
            grid: sorted.grid,
            out_of_range,
            values: Values::Node(fields),
        })
    }

    /// Build a table of element sub-fields, **shared** with the caller — see
    /// [`from_node_fields`](Self::from_node_fields).
    ///
    /// ```
    /// # use pyrucast::aggregate::Aggregate;
    /// # use pyrucast::atoms::{ElementType, Node};
    /// # use pyrucast::containers::element_field::SubElementField;
    /// # use pyrucast::containers::evolution::{OutOfRange, SubEvolution, ValueKind};
    /// # use pyrucast::containers::field::SubField;
    /// # use pyrucast::containers::finite_element_space::FiniteElementSpace;
    /// # use pyrucast::containers::mesh::{Mesh, SubMesh};
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # let coords = Handle::new(Coords::new(2).unwrap());
    /// # let n: Vec<Node> = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]
    /// #     .iter().map(|p| Node::create_in(coords.clone(), p).unwrap()).collect();
    /// # let mut sm = SubMesh::new(coords.clone(), ElementType::TRI3);
    /// # sm.add_cell(&[n[0].id(), n[1].id(), n[2].id()]).unwrap();
    /// # let fes = FiniteElementSpace::lagrange1(&Mesh::from_submesh(sm)).unwrap();
    /// let make = |v: f64| -> pyrucast::Result<Handle<SubElementField>> {
    ///     Ok(Handle::new(SubElementField::from_uniform_per_component(
    ///         fes.get(0)?, vec!["T".into()], &[v])?))
    /// };
    /// let e = SubEvolution::from_element_fields(vec![(0.0, make(20.0)?), (1.0, make(120.0)?)],
    ///                                           OutOfRange::Error)?;
    /// assert_eq!(e.kind(), ValueKind::Element);
    /// # Ok::<(), pyrucast::PyrucastError>(())
    /// ```
    pub fn from_element_fields<A: Abscissa>(
        samples: Vec<(A, Handle<SubElementField>)>,
        out_of_range: OutOfRange,
    ) -> Result<Self> {
        let (xs, fs): (Vec<Vec<f64>>, Vec<Handle<SubElementField>>) = samples
            .into_iter()
            .map(|(x, f)| (x.coordinates(), f))
            .unzip();
        let sorted = sort_abscissas(xs, out_of_range)?;
        let fields: Vec<Handle<SubElementField>> =
            sorted.order.iter().map(|&i| fs[i].clone()).collect();
        check_same_layout(&fields, "element")?;
        Ok(SubEvolution {
            abscissa_type: default_abscissa_types(sorted.dims),
            abscissas: sorted.flat,
            dims: sorted.dims,
            grid: sorted.grid,
            out_of_range,
            values: Values::Element(fields),
        })
    }

    /// The tabulated values.
    ///
    /// ```
    /// # use pyrucast::containers::evolution::{OutOfRange, SubEvolution, Values};
    /// let c = SubEvolution::from_scalars(vec![(0.0, 20.0), (1.0, 120.0)], OutOfRange::Clamp)?;
    /// // The **tabulated** values — without interpolation.
    /// assert!(matches!(c.values(), Values::Scalar { values, .. } if values == &[20.0, 120.0]));
    /// # Ok::<(), pyrucast::PyrucastError>(())
    /// ```
    pub fn values(&self) -> &Values {
        &self.values
    }

    /// The name of each variable — never empty, one per variable.
    ///
    /// ```
    /// # use pyrucast::containers::evolution::{OutOfRange, SubEvolution};
    /// let c = SubEvolution::from_scalars(vec![(0.0, 20.0), (1.0, 120.0)], OutOfRange::Clamp)?;
    /// assert_eq!(c.abscissa_types(), ["absc1"]); // named by default
    /// assert_eq!(c.with_abscissa_types(vec!["T".into()])?.abscissa_types(), ["T"]);
    /// # Ok::<(), pyrucast::PyrucastError>(())
    /// ```
    pub fn abscissa_types(&self) -> &[String] {
        &self.abscissa_type
    }

    /// How many variables each abscissa has: 1 for a curve, more for a table.
    ///
    /// ```
    /// # use pyrucast::containers::evolution::{OutOfRange, SubEvolution};
    /// # let curve = SubEvolution::from_scalars(vec![(0.0, 20.0), (1.0, 120.0)], OutOfRange::Clamp).unwrap();
    /// assert_eq!(curve.dims(), 1);
    /// ```
    pub fn dims(&self) -> usize {
        self.dims
    }

    /// What a law gives — `Some` on a table of numbers (named
    /// [`DEFAULT_ORDINATE`] unless set), `None` on a table of fields, whose
    /// components name its values.
    ///
    /// ```
    /// # use pyrucast::containers::evolution::{OutOfRange, SubEvolution};
    /// # let curve = SubEvolution::from_scalars(vec![(0.0, 20.0), (1.0, 120.0)], OutOfRange::Clamp).unwrap();
    /// let c = curve.with_ordinate_type("young".into())?;
    /// assert_eq!(c.ordinate_type(), Some("young"));
    /// # Ok::<(), pyrucast::PyrucastError>(())
    /// ```
    pub fn ordinate_type(&self) -> Option<&str> {
        match &self.values {
            Values::Scalar { ordinate_type, .. } => Some(ordinate_type),
            Values::Node(_) | Values::Element(_) => None,
        }
    }

    /// Where a law applies: the Gauss points of this FE subspace. `None` on a
    /// law that applies wherever it is handed a zone, and on a table of fields
    /// (which lies on its fields' support).
    ///
    /// ```
    /// # use pyrucast::aggregate::Aggregate;
    /// # use pyrucast::atoms::{ElementType, Node};
    /// # use pyrucast::containers::evolution::{OutOfRange, SubEvolution};
    /// # use pyrucast::containers::finite_element_space::FiniteElementSpace;
    /// # use pyrucast::containers::mesh::{Mesh, SubMesh};
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # let coords = Handle::new(Coords::new(2).unwrap());
    /// # let n: Vec<Node> = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]
    /// #     .iter().map(|p| Node::create_in(coords.clone(), p).unwrap()).collect();
    /// # let mut sm = SubMesh::new(coords.clone(), ElementType::TRI3);
    /// # sm.add_cell(&[n[0].id(), n[1].id(), n[2].id()]).unwrap();
    /// # let fes = FiniteElementSpace::lagrange1(&Mesh::from_submesh(sm)).unwrap();
    /// let law = SubEvolution::from_scalars(vec![(20.0, 210e3), (320.0, 190e3)], OutOfRange::Clamp)?;
    /// assert!(law.support().is_none());
    /// let steel = law.with_support(Some(fes.get(0)?))?;
    /// assert!(steel.support().is_some_and(|s| s.same_object(&fes.get(0).unwrap())));
    /// # Ok::<(), pyrucast::PyrucastError>(())
    /// ```
    pub fn support(&self) -> Option<&Handle<SubFiniteElementSpace>> {
        match &self.values {
            Values::Scalar { support, .. } => support.as_ref(),
            Values::Node(_) | Values::Element(_) => None,
        }
    }

    /// Rename the variables, one name per variable. Errors on another count of
    /// names (an empty list included): a variable always has a name.
    ///
    /// ```
    /// # use pyrucast::containers::evolution::{OutOfRange, SubEvolution};
    /// # let curve = SubEvolution::from_scalars(vec![(0.0, 20.0), (1.0, 120.0)], OutOfRange::Clamp).unwrap();
    /// let mut c = curve;
    /// c.set_abscissa_types(vec!["time".into()])?;
    /// assert_eq!(c.abscissa_types(), ["time"]);
    /// // One name per variable: a curve has one, and keeps it.
    /// assert!(c.set_abscissa_types(vec!["T".into(), "phi".into()]).is_err());
    /// assert!(c.set_abscissa_types(Vec::new()).is_err());
    /// # Ok::<(), pyrucast::PyrucastError>(())
    /// ```
    pub fn set_abscissa_types(&mut self, types: Vec<String>) -> Result<()> {
        if types.len() != self.dims {
            return Err(PyrucastError::Message(format!(
                "abscissa types: {} given for an abscissa of {} variable(s) — one name per \
                 variable",
                types.len(),
                self.dims
            )));
        }
        self.abscissa_type = types;
        Ok(())
    }

    /// Name what a law gives. Errors on a table of fields, whose components
    /// name its values.
    ///
    /// ```
    /// # use pyrucast::containers::evolution::{OutOfRange, SubEvolution};
    /// # let curve = SubEvolution::from_scalars(vec![(0.0, 20.0), (1.0, 120.0)], OutOfRange::Clamp).unwrap();
    /// let mut c = curve;
    /// c.set_ordinate_type("young".into())?;
    /// assert_eq!(c.ordinate_type(), Some("young"));
    /// # Ok::<(), pyrucast::PyrucastError>(())
    /// ```
    pub fn set_ordinate_type(&mut self, t: String) -> Result<()> {
        match &mut self.values {
            Values::Scalar { ordinate_type, .. } => {
                *ordinate_type = t;
                Ok(())
            }
            Values::Node(_) | Values::Element(_) => Err(PyrucastError::Message(format!(
                "ordinate type applies to scalar evolutions only (this one is {}): a field \
                 names its values by its components",
                self.values.kind().label()
            ))),
        }
    }

    /// Set where a law applies (`None`: wherever it is handed a zone). Errors
    /// on a table of fields, which lies on its fields' support.
    ///
    /// ```
    /// # use pyrucast::aggregate::Aggregate;
    /// # use pyrucast::atoms::{ElementType, Node};
    /// # use pyrucast::containers::evolution::{OutOfRange, SubEvolution};
    /// # use pyrucast::containers::finite_element_space::FiniteElementSpace;
    /// # use pyrucast::containers::mesh::{Mesh, SubMesh};
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # let coords = Handle::new(Coords::new(2).unwrap());
    /// # let n: Vec<Node> = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]
    /// #     .iter().map(|p| Node::create_in(coords.clone(), p).unwrap()).collect();
    /// # let mut sm = SubMesh::new(coords.clone(), ElementType::TRI3);
    /// # sm.add_cell(&[n[0].id(), n[1].id(), n[2].id()]).unwrap();
    /// # let fes = FiniteElementSpace::lagrange1(&Mesh::from_submesh(sm)).unwrap();
    /// let mut law = SubEvolution::from_scalars(vec![(20.0, 50.0)], OutOfRange::Clamp)?;
    /// law.set_support(Some(fes.get(0)?))?;
    /// assert!(law.support().is_some());
    /// law.set_support(None)?;
    /// assert!(law.support().is_none());
    /// # Ok::<(), pyrucast::PyrucastError>(())
    /// ```
    pub fn set_support(&mut self, s: Option<Handle<SubFiniteElementSpace>>) -> Result<()> {
        match &mut self.values {
            Values::Scalar { support, .. } => {
                *support = s;
                Ok(())
            }
            Values::Node(_) | Values::Element(_) => Err(PyrucastError::Message(
                "support applies to scalar evolutions only: a table of fields lies on its \
                 fields' support"
                    .into(),
            )),
        }
    }

    /// Builder form of [`SubEvolution::set_abscissa_types`].
    ///
    /// ```
    /// # use pyrucast::containers::evolution::{OutOfRange, SubEvolution};
    /// // Chained form, to name the variable at build time.
    /// let c = SubEvolution::from_scalars(vec![(20.0, 210_000.0), (300.0, 180_000.0)], OutOfRange::Clamp)?
    ///     .with_abscissa_types(vec!["T".into()])?;
    /// assert_eq!(c.abscissa_types(), ["T"]);
    /// # Ok::<(), pyrucast::PyrucastError>(())
    /// ```
    pub fn with_abscissa_types(mut self, types: Vec<String>) -> Result<Self> {
        self.set_abscissa_types(types)?;
        Ok(self)
    }

    /// Builder form of [`SubEvolution::set_ordinate_type`].
    ///
    /// ```
    /// # use pyrucast::containers::evolution::{OutOfRange, SubEvolution};
    /// # let curve = SubEvolution::from_scalars(vec![(0.0, 20.0), (1.0, 120.0)], OutOfRange::Clamp).unwrap();
    /// // A Young's modulus that depends on temperature: the two names set
    /// // together make the curve a named transfer function.
    /// let c = curve
    ///     .with_abscissa_types(vec!["T".into()])?
    ///     .with_ordinate_type("young".into())?;
    /// assert_eq!((c.abscissa_types(), c.ordinate_type()), (&["T".to_string()][..], Some("young")));
    /// # Ok::<(), pyrucast::PyrucastError>(())
    /// ```
    pub fn with_ordinate_type(mut self, t: String) -> Result<Self> {
        self.set_ordinate_type(t)?;
        Ok(self)
    }

    /// Builder form of [`SubEvolution::set_support`] — see
    /// [`support`](Self::support).
    ///
    /// ```
    /// # use pyrucast::aggregate::Aggregate;
    /// # use pyrucast::atoms::{ElementType, Node};
    /// # use pyrucast::containers::evolution::{OutOfRange, SubEvolution};
    /// # use pyrucast::containers::finite_element_space::FiniteElementSpace;
    /// # use pyrucast::containers::mesh::{Mesh, SubMesh};
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # let coords = Handle::new(Coords::new(2).unwrap());
    /// # let n: Vec<Node> = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]
    /// #     .iter().map(|p| Node::create_in(coords.clone(), p).unwrap()).collect();
    /// # let mut sm = SubMesh::new(coords.clone(), ElementType::TRI3);
    /// # sm.add_cell(&[n[0].id(), n[1].id(), n[2].id()]).unwrap();
    /// # let fes = FiniteElementSpace::lagrange1(&Mesh::from_submesh(sm)).unwrap();
    /// // The steel's conductivity, at the Gauss points of the steel's subspace.
    /// let k = SubEvolution::from_scalars(vec![(20.0, 50.0), (500.0, 30.0)], OutOfRange::Clamp)?
    ///     .with_support(Some(fes.get(0)?))?;
    /// assert!(k.support().is_some());
    /// # Ok::<(), pyrucast::PyrucastError>(())
    /// ```
    pub fn with_support(mut self, support: Option<Handle<SubFiniteElementSpace>>) -> Result<Self> {
        self.set_support(support)?;
        Ok(self)
    }

    /// A copy of this curve whose variable `from` is named `to`; the original
    /// keeps its names, and a table of fields shares its fields with it.
    /// Errors if the curve reads no `from`, or already reads a `to`.
    ///
    /// ```
    /// # use pyrucast::containers::evolution::{OutOfRange, SubEvolution};
    /// let c = SubEvolution::from_scalars(vec![(0.0, 20.0), (1.0, 120.0)], OutOfRange::Clamp)?;
    /// let in_time = c.rename_abscissa("absc1", "t")?;
    /// assert_eq!((c.abscissa_types(), in_time.abscissa_types()),
    ///            (&["absc1".to_string()][..], &["t".to_string()][..]));
    /// assert!(c.rename_abscissa("T", "t").is_err());
    /// # Ok::<(), pyrucast::PyrucastError>(())
    /// ```
    pub fn rename_abscissa(&self, from: &str, to: &str) -> Result<Self> {
        let Some(i) = self.abscissa_type.iter().position(|n| n == from) else {
            return Err(PyrucastError::Message(format!(
                "rename_abscissa: {} reads no '{from}' (it reads {})",
                self.label(),
                quoted(self.abscissa_type.iter().map(String::as_str))
            )));
        };
        if from != to && self.abscissa_type.iter().any(|n| n == to) {
            return Err(PyrucastError::Message(format!(
                "rename_abscissa: {} already reads '{to}'",
                self.label()
            )));
        }
        let mut out = self.clone();
        out.abscissa_type[i] = to.into();
        Ok(out)
    }

    /// Number of samples.
    ///
    /// ```
    /// # use pyrucast::containers::evolution::{OutOfRange, SubEvolution};
    /// # let curve = SubEvolution::from_scalars(vec![(0.0, 20.0), (1.0, 120.0)], OutOfRange::Clamp).unwrap();
    /// assert_eq!(curve.len(), 2); // two tabulated points
    /// ```
    pub fn len(&self) -> usize {
        self.values.len()
    }

    /// Whether the curve holds no sample (never true for a constructed one).
    ///
    /// ```
    /// # use pyrucast::containers::evolution::{OutOfRange, SubEvolution};
    /// # let curve = SubEvolution::from_scalars(vec![(0.0, 20.0), (1.0, 120.0)], OutOfRange::Clamp).unwrap();
    /// assert!(!curve.is_empty());
    /// ```
    pub fn is_empty(&self) -> bool {
        self.values.len() == 0
    }

    /// The abscissas, [`dims`](Self::dims) per sample in sample order — for a
    /// curve, its abscissas, sorted strictly increasing.
    ///
    /// ```
    /// # use pyrucast::containers::evolution::{OutOfRange, SubEvolution};
    /// # let curve = SubEvolution::from_scalars(vec![(0.0, 20.0), (1.0, 120.0)], OutOfRange::Clamp).unwrap();
    /// assert_eq!(curve.abscissas(), &[0.0, 1.0]); // always increasing
    /// ```
    pub fn abscissas(&self) -> &[f64] {
        &self.abscissas
    }

    /// This curve's value kind.
    ///
    /// ```
    /// # use pyrucast::containers::evolution::{OutOfRange, SubEvolution, ValueKind};
    /// # let curve = SubEvolution::from_scalars(vec![(0.0, 20.0), (1.0, 120.0)], OutOfRange::Clamp).unwrap();
    /// assert_eq!(curve.kind(), ValueKind::Scalar);
    /// ```
    pub fn kind(&self) -> ValueKind {
        self.values.kind()
    }

    /// This curve's stored out-of-range policy.
    ///
    /// ```
    /// # use pyrucast::containers::evolution::{OutOfRange, SubEvolution};
    /// # let curve = SubEvolution::from_scalars(vec![(0.0, 20.0), (1.0, 120.0)], OutOfRange::Clamp).unwrap();
    /// assert_eq!(curve.out_of_range(), OutOfRange::Clamp);
    /// ```
    pub fn out_of_range(&self) -> OutOfRange {
        self.out_of_range
    }

    /// The `(abscissa, value)` points of a **scalar** curve, in abscissa
    /// order. Errors if the curve carries fields, or is a table.
    ///
    /// ```
    /// # use pyrucast::containers::evolution::{OutOfRange, SubEvolution};
    /// # let curve = SubEvolution::from_scalars(vec![(0.0, 20.0), (1.0, 120.0)], OutOfRange::Clamp).unwrap();
    /// assert_eq!(curve.scalar_series()?, vec![(0.0, 20.0), (1.0, 120.0)]);
    /// # Ok::<(), pyrucast::PyrucastError>(())
    /// ```
    pub fn scalar_series(&self) -> Result<Vec<(f64, f64)>> {
        let Values::Scalar { values, .. } = &self.values else {
            return Err(PyrucastError::Message(
                "scalar_series: this evolution carries fields, not scalars".into(),
            ));
        };
        if self.dims != 1 {
            return Err(PyrucastError::Message(format!(
                "scalar_series: a table of {} variables is not an X-Y curve",
                self.dims
            )));
        }
        Ok(self
            .abscissas
            .iter()
            .copied()
            .zip(values.iter().copied())
            .collect())
    }

    /// Plot this single curve — see [`Evolution::plot`]. Delegates to a
    /// one-zone [`Evolution`] wrapping a clone of `self`.
    #[cfg(feature = "viz")]
    #[allow(clippy::too_many_arguments)]
    pub fn plot(
        &self,
        view: crate::viz::View,
        save: Option<&std::path::Path>,
        mesh: Option<&crate::containers::mesh::Mesh>,
        component: Option<&str>,
        scale: crate::viz::ColorScale,
        smooth: usize,
        frame: Option<usize>,
        x_label: Option<&str>,
        y_label: Option<&str>,
        title: Option<&str>,
    ) -> Result<()> {
        let evo = Evolution {
            subs: vec![Handle::new(self.clone())],
        };
        evo.plot(
            view, save, mesh, component, scale, smooth, frame, x_label, y_label, title,
        )
    }

    /// Interpolate a **law** at uniform values, read by name. `policy`
    /// overrides the stored [`OutOfRange`] for this query when `Some`. Errors on
    /// a table of fields, on a variable the input lacks, on a name given twice,
    /// or on a table that is not a full grid when rounding confuses its samples.
    ///
    /// On a full grid the interpolation is multilinear. Any other table is read
    /// in the triangle of samples that holds the point (a tetrahedron for three
    /// variables, and so on), linearly between its corners.
    ///
    /// ```
    /// # use pyrucast::containers::evolution::{OutOfRange, SubEvolution};
    /// let sy = SubEvolution::from_scalars(
    ///     vec![([20.0, 0.0], 300.0), ([20.0, 1.0], 450.0),
    ///          ([500.0, 0.0], 200.0), ([500.0, 0.5], 260.0), ([500.0, 1.0], 320.0)],
    ///     OutOfRange::Error)?
    ///     .with_abscissa_types(vec!["T".into(), "phi".into()])?;
    /// // (300, 0.4) is in the triangle (20, 0), (20, 1), (500, 0.5): the last
    /// // corner weighs what gives T = 300, the second what is left of phi = 0.4.
    /// let c = (300.0 - 20.0) / 480.0;
    /// let b = 0.4 - 0.5 * c;
    /// let expected = (1.0 - b - c) * 300.0 + b * 450.0 + c * 260.0;
    /// assert!((sy.interpolate_scalar(&[("phi", 0.4), ("T", 300.0)], None)? - expected).abs() < 1e-9);
    /// // A variable the input lacks is refused, and named.
    /// assert!(sy.interpolate_scalar(&[("T", 300.0)], None).is_err());
    /// # Ok::<(), pyrucast::PyrucastError>(())
    /// ```
    pub fn interpolate_scalar(&self, x: &[(&str, f64)], policy: Option<OutOfRange>) -> Result<f64> {
        check_unique(x)?;
        let Values::Scalar { values, .. } = &self.values else {
            return Err(PyrucastError::Message(format!(
                "evolution: {} gives fields, not a number — use interpolate_node_field or \
                 interpolate_element_field",
                self.label()
            )));
        };
        let xc = self.read_uniform(x)?;
        self.reading(policy)?.value(values, &xc[..self.dims])
    }

    /// Interpolate into a **node sub-field**: a table of node fields at
    /// uniform values, or a law mapped through a node field like `cos`, its
    /// variables read from the components named like them and its output
    /// named after its ordinate. Errors on a law with a support (it applies at
    /// Gauss points), a law at uniform values (nothing places it on nodes), a
    /// table of element fields, or a table of fields at a field.
    ///
    /// ```
    /// # use pyrucast::aggregate::Aggregate;
    /// # use pyrucast::atoms::Node;
    /// # use pyrucast::containers::evolution::{Input, OutOfRange, SubEvolution};
    /// # use pyrucast::containers::field::SubField;
    /// # use pyrucast::containers::node_field::NodeField;
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # use pyrucast::ops::mesh;
    /// # let coords = Handle::new(Coords::new(2).unwrap());
    /// # let n: Vec<Node> = [[0.0, 0.0], [1.0, 0.0]]
    /// #     .iter().map(|p| Node::create_in(coords.clone(), p).unwrap()).collect();
    /// # let support = mesh::poi1_from_nodes(&n).unwrap();
    /// # let temp = NodeField::from_submesh(&support.get(0).unwrap(), vec!["T".into()]).unwrap();
    /// # temp.get(0).unwrap().write().set_uniform("T", 120.0).unwrap();
    /// // A conductivity that depends on temperature: the names hook it onto
    /// // the field — the abscissa names the component read, the ordinate the
    /// // one produced.
    /// let law = SubEvolution::from_scalars(vec![(20.0, 50.0), (120.0, 30.0)], OutOfRange::Clamp)?
    ///     .with_abscissa_types(vec!["T".into()])?
    ///     .with_ordinate_type("k".into())?;
    /// let k = law.interpolate_node_field(Input::Field(&*temp.get(0)?.read()), None)?;
    /// assert_eq!(k.components(), &["k".to_string()]);
    /// assert_eq!(k.value(n[0].id(), "k")?, 30.0);
    /// # Ok::<(), pyrucast::PyrucastError>(())
    /// ```
    pub fn interpolate_node_field(
        &self,
        input: Input<'_, SubNodeField>,
        policy: Option<OutOfRange>,
    ) -> Result<SubNodeField> {
        match (input, &self.values) {
            (Input::Uniform(x), Values::Node(fields)) => {
                check_unique(x)?;
                let xc = self.read_uniform(x)?;
                let w = self.reading(policy)?.weights(&xc[..self.dims])?;
                Ok(blend(fields, &w))
            }
            (Input::Uniform(_), Values::Scalar { .. }) => Err(PyrucastError::Message(format!(
                "evolution: {} at uniform values gives one number, which places nothing on \
                 nodes — interpolate it at a node field, or use interpolate_scalar",
                self.label()
            ))),
            (
                Input::Field(_),
                Values::Scalar {
                    support: Some(s), ..
                },
            ) => Err(self.gauss_points_err(s)),
            (Input::Field(f), Values::Scalar { support: None, .. }) => {
                let reading = self.reading(policy)?;
                map_through(&[&reading], f, &|| f.support().read().to_string())
            }
            (_, Values::Element(_)) => Err(PyrucastError::Message(format!(
                "evolution: {} gives no node field",
                self.label()
            ))),
            (Input::Field(_), Values::Node(_)) => Err(field_at_field_err()),
        }
    }

    /// Interpolate into an **element sub-field**: a table of element fields at
    /// uniform values; a law at uniform values, as a constant zone on its
    /// support; or a law mapped through an element field, on that zone (which
    /// must lie on the law's support, when it has one). Errors otherwise — see
    /// [`interpolate_node_field`](Self::interpolate_node_field).
    ///
    /// ```
    /// # use pyrucast::aggregate::Aggregate;
    /// # use pyrucast::atoms::{ElementType, Node};
    /// # use pyrucast::containers::evolution::{Input, OutOfRange, SubEvolution};
    /// # use pyrucast::containers::finite_element_space::FiniteElementSpace;
    /// # use pyrucast::containers::mesh::{Mesh, SubMesh};
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # let coords = Handle::new(Coords::new(2).unwrap());
    /// # let n: Vec<Node> = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]
    /// #     .iter().map(|p| Node::create_in(coords.clone(), p).unwrap()).collect();
    /// # let mut sm = SubMesh::new(coords.clone(), ElementType::TRI3);
    /// # sm.add_cell(&[n[0].id(), n[1].id(), n[2].id()]).unwrap();
    /// # let fes = FiniteElementSpace::lagrange1(&Mesh::from_submesh(sm)).unwrap();
    /// // The steel's E(T), placed on the steel's subspace.
    /// let e = SubEvolution::from_scalars(vec![(20.0, 210e3), (320.0, 190e3)], OutOfRange::Clamp)?
    ///     .with_abscissa_types(vec!["T".into()])?
    ///     .with_ordinate_type("E".into())?
    ///     .with_support(Some(fes.get(0)?))?;
    /// let zone = e.interpolate_element_field(Input::Uniform(&[("T", 170.0)]), None)?;
    /// assert_eq!(zone.value(0, 0, "E")?, 200e3);
    /// # Ok::<(), pyrucast::PyrucastError>(())
    /// ```
    pub fn interpolate_element_field(
        &self,
        input: Input<'_, SubElementField>,
        policy: Option<OutOfRange>,
    ) -> Result<SubElementField> {
        match (input, &self.values) {
            (Input::Uniform(x), Values::Element(fields)) => {
                check_unique(x)?;
                let xc = self.read_uniform(x)?;
                let w = self.reading(policy)?.weights(&xc[..self.dims])?;
                Ok(blend(fields, &w))
            }
            (
                Input::Uniform(x),
                Values::Scalar {
                    values,
                    ordinate_type,
                    support,
                },
            ) => {
                check_unique(x)?;
                let s = support.as_ref().ok_or_else(|| self.no_support_err())?;
                let xc = self.read_uniform(x)?;
                let v = self.reading(policy)?.value(values, &xc[..self.dims])?;
                SubElementField::from_uniform_per_component(
                    s.clone(),
                    vec![ordinate_type.clone()],
                    &[v],
                )
            }
            (Input::Field(z), Values::Scalar { support, .. }) => {
                let zs = z.support();
                if let Some(s) = support
                    && !s.same_object(&zs)
                {
                    return Err(self.support_not_in_input_err(s));
                }
                let reading = self.reading(policy)?;
                map_through(&[&reading], z, &|| zs.read().to_string())
            }
            (_, Values::Node(_)) => Err(PyrucastError::Message(format!(
                "evolution: {} gives no element field",
                self.label()
            ))),
            (Input::Field(_), Values::Element(_)) => Err(field_at_field_err()),
        }
    }

    /// The curve, for an error message: `the curve 'E'` for a law.
    fn label(&self) -> String {
        match &self.values {
            Values::Scalar { ordinate_type, .. } => format!("the curve '{ordinate_type}'"),
            Values::Node(_) => "the curve of node fields".into(),
            Values::Element(_) => "the curve of element fields".into(),
        }
    }

    /// The values uniform `x` gives to this curve's variables, in the curve's
    /// order — `dims` of them, on the stack.
    fn read_uniform(&self, x: &[(&str, f64)]) -> Result<[f64; MAX_ABSCISSAS]> {
        let mut out = [0.0; MAX_ABSCISSAS];
        for (slot, name) in out.iter_mut().zip(&self.abscissa_type) {
            *slot = x
                .iter()
                .find(|(n, _)| *n == name.as_str())
                .map(|&(_, v)| v)
                .ok_or_else(|| self.missing_err(name, x.iter().map(|(n, _)| *n)))?;
        }
        Ok(out)
    }

    fn missing_err<'a>(&self, name: &str, given: impl Iterator<Item = &'a str>) -> PyrucastError {
        PyrucastError::Message(format!(
            "evolution: {} reads '{name}'; the input gives {}",
            self.label(),
            quoted(given)
        ))
    }

    fn no_support_err(&self) -> PyrucastError {
        PyrucastError::Message(format!(
            "evolution: {} has no support — give it one, or interpolate it at a field",
            self.label()
        ))
    }

    fn gauss_points_err(&self, s: &Handle<SubFiniteElementSpace>) -> PyrucastError {
        PyrucastError::Message(format!(
            "evolution: {} applies at the Gauss points of {} — a node field has none",
            self.label(),
            s.read()
        ))
    }

    fn support_not_in_input_err(&self, s: &Handle<SubFiniteElementSpace>) -> PyrucastError {
        PyrucastError::Message(format!(
            "evolution: {} applies on {}, on which the input has no zone",
            self.label(),
            s.read()
        ))
    }

    /// How one call reads this curve, `policy` overriding its own.
    fn reading(&self, policy: Option<OutOfRange>) -> Result<Reading<'_>> {
        let policy = policy.unwrap_or(self.out_of_range);
        if !self.grid && policy == OutOfRange::Extrapolate {
            return Err(extrapolate_err());
        }
        let simplices = if self.grid {
            None
        } else {
            let cloud = Cloud::new(&self.abscissas, &self.abscissa_type);
            Some(Simplices::new(cloud)?)
        };
        Ok(Reading {
            curve: self,
            policy,
            simplices,
            reach: if policy == OutOfRange::Error {
                0.0
            } else {
                f64::INFINITY
            },
        })
    }

    /// The abscissa of sample `i` along variable `level`.
    fn coordinate(&self, i: usize, level: usize) -> f64 {
        self.abscissas[i * self.dims + level]
    }

    /// First sample of `[lo, hi)` whose coordinate along `level` fails `keep`
    /// — the samples of a group are sorted along the next variable, so a
    /// binary search finds it.
    fn partition(&self, level: usize, lo: usize, hi: usize, keep: impl Fn(f64) -> bool) -> usize {
        let (mut lo, mut hi) = (lo, hi);
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            if keep(self.coordinate(mid, level)) {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        lo
    }

    /// On a grid, weigh the samples `[s, e)` — one group, all sharing their
    /// first `level` coordinates — at `x`, along variable `level` and the ones
    /// after it, scaling every weight by `w`.
    #[allow(clippy::too_many_arguments)]
    fn gather(
        &self,
        level: usize,
        s: usize,
        e: usize,
        x: &[f64],
        policy: OutOfRange,
        w: f64,
        out: &mut Weights,
    ) -> Result<()> {
        let at = |i: usize| self.coordinate(i, level);
        // The group of samples sharing sample `i`'s value along `level`.
        let group_end = |i: usize| self.partition(level, i, e, |v| v <= at(i));
        let group_start = |i: usize| self.partition(level, s, i, |v| v < at(i));
        let first = (s, group_end(s));
        let last = (group_start(e - 1), e);
        let xl = x[level];
        let k = self.partition(level, s, e, |v| v < xl);
        // The two groups to weigh, and the second's weight `t`.
        let (lo, hi, t) = if k < e && at(k) == xl {
            return self.descend(level, (k, group_end(k)), x, policy, w, out);
        } else if k == s || k == e {
            let below = k == s;
            match policy {
                OutOfRange::Error => {
                    return Err(PyrucastError::Message(format!(
                        "evolution: abscissa {xl} ({}) is outside the tabulated range [{}, {}]",
                        self.abscissa_type[level],
                        at(s),
                        at(e - 1)
                    )))
                }
                OutOfRange::Clamp => {
                    let g = if below { first } else { last };
                    return self.descend(level, g, x, policy, w, out);
                }
                OutOfRange::Extrapolate => {
                    if first.1 == e {
                        return self.descend(level, first, x, policy, w, out);
                    }
                    let (a, b) = if below {
                        (first, (first.1, group_end(first.1)))
                    } else {
                        ((group_start(last.0 - 1), last.0), last)
                    };
                    (a, b, (xl - at(a.0)) / (at(b.0) - at(a.0)))
                }
            }
        } else {
            let lo = (group_start(k - 1), k);
            let hi = (k, group_end(k));
            (lo, hi, (xl - at(lo.0)) / (at(hi.0) - at(lo.0)))
        };
        self.descend(level, lo, x, policy, w * (1.0 - t), out)?;
        self.descend(level, hi, x, policy, w * t, out)
    }

    /// Carry on with the group `g` along the next variable, or weigh its
    /// single sample when `level` was the last.
    fn descend(
        &self,
        level: usize,
        g: (usize, usize),
        x: &[f64],
        policy: OutOfRange,
        w: f64,
        out: &mut Weights,
    ) -> Result<()> {
        if level + 1 == self.dims {
            out.push(g.0, w);
            Ok(())
        } else {
            self.gather(level + 1, g.0, g.1, x, policy, w, out)
        }
    }
}

/// How one call reads a curve, settled before any point is read and shared by
/// all the zones it is read on.
struct Reading<'a> {
    curve: &'a SubEvolution,
    policy: OutOfRange,
    /// `None` on a grid, which is read without them.
    simplices: Option<Simplices>,
    /// How far from the domain of the simplices a point is read.
    reach: f64,
}

impl Reading<'_> {
    /// The samples `x` weighs in, and their weights.
    fn weights(&self, x: &[f64]) -> Result<Weights> {
        let curve = self.curve;
        let Some(simplices) = &self.simplices else {
            let mut out = Weights::new();
            curve.gather(0, 0, curve.len(), x, self.policy, 1.0, &mut out)?;
            return Ok(out);
        };
        let (weights, distance) = simplices.nearest(x);
        // False when `x` is not a number: neither is its distance.
        if distance <= self.reach {
            return Ok(weights);
        }
        let point: Vec<String> = curve
            .abscissa_type
            .iter()
            .zip(x)
            .map(|(name, v)| format!("{name} = {v}"))
            .collect();
        Err(PyrucastError::Message(format!(
            "evolution: ({}) is outside the domain the samples of {} cover",
            point.join(", "),
            curve.label()
        )))
    }

    /// The value of a law at `x`, `values` being its numbers — handed in by the
    /// caller, who matched the kind once rather than at every point.
    fn value(&self, values: &[f64], x: &[f64]) -> Result<f64> {
        Ok(self.weights(x)?.iter().map(|(i, w)| values[i] * w).sum())
    }
}

/// Map `field`, one zone, through every law of `readings`, one output component
/// per curve, named after its ordinate.
///
/// What each curve takes from the zone — its variables' components — is settled
/// **once**, before the rows are walked; a row then gathers its abscissas on the
/// stack and weighs the samples without allocating. `place` names the zone's
/// support, for the message of a component given twice.
fn map_through<F>(readings: &[&Reading], field: &F, place: &dyn Fn() -> String) -> Result<F>
where
    F: SubField + Clone,
{
    let mut names: Vec<String> = Vec::with_capacity(readings.len());
    let mut reads: Vec<(&[f64], Vec<usize>, &Reading)> = Vec::with_capacity(readings.len());
    for &reading in readings {
        let curve = reading.curve;
        let Values::Scalar {
            values,
            ordinate_type,
            ..
        } = &curve.values
        else {
            return Err(field_at_field_err());
        };
        let mut idx = Vec::with_capacity(curve.dims);
        for name in &curve.abscissa_type {
            idx.push(field.component_index(name).ok_or_else(|| {
                curve.missing_err(name, field.components().iter().map(String::as_str))
            })?);
        }
        if names.contains(ordinate_type) {
            return Err(two_curves_err(ordinate_type, &place()));
        }
        names.push(ordinate_type.clone());
        reads.push((values.as_slice(), idx, reading));
    }
    let nc = field.component_count();
    let k = readings.len();
    let mut out = field.same_support_with(names)?;
    // Each output row written once, from its own input row ⇒ the result does
    // not depend on the thread count; the first out-of-range point aborts.
    field
        .values()
        .par_chunks(nc)
        .zip(out.values_mut().par_chunks_mut(k))
        .with_min_len((MIN_PARALLEL_LEN / nc.max(1)).max(1))
        .try_for_each(|(row, slot)| -> Result<()> {
            let mut x = [0.0_f64; MAX_ABSCISSAS];
            for (j, (values, idx, reading)) in reads.iter().enumerate() {
                for (v, &i) in idx.iter().enumerate() {
                    x[v] = row[i];
                }
                slot[j] = reading.value(values, &x[..idx.len()])?;
            }
            Ok(())
        })?;
    Ok(out)
}

impl fmt::Debug for SubEvolution {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SubEvolution")
            .field("samples", &self.len())
            .field("dims", &self.dims)
            .field("kind", &self.kind().label())
            .field("out_of_range", &self.out_of_range.name())
            .finish()
    }
}

impl fmt::Display for SubEvolution {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "SubEvolution: {} sample(s), {} value(s), out_of_range={}",
            self.len(),
            self.kind().label(),
            self.out_of_range.name()
        )
    }
}

impl crate::dump::Dump for SubEvolution {
    fn render(&self, opts: &crate::dump::DumpOptions) -> String {
        use crate::dump::{fmt_float, table};
        let tuple = |names: &[String]| match names {
            [one] => one.clone(),
            many => format!("({})", many.join(", ")),
        };
        let value_header = match &self.values {
            Values::Scalar { ordinate_type, .. } => ordinate_type.clone(),
            Values::Node(fields) => tuple(fields[0].read().components()),
            Values::Element(fields) => tuple(fields[0].read().components()),
        };
        let headers = vec![tuple(&self.abscissa_type), value_header];
        let rows: Vec<Vec<String>> = self
            .abscissas
            .chunks(self.dims)
            .enumerate()
            .map(|(k, x)| {
                let cell = match &self.values {
                    Values::Scalar { values, .. } => fmt_float(values[k], opts.precision),
                    Values::Node(fields) => {
                        format!("SubNodeField({} node(s))", fields[k].read().node_count())
                    }
                    Values::Element(fields) => {
                        format!("SubElementField({} cell(s))", fields[k].read().cell_count())
                    }
                };
                let abscissa = match x {
                    [one] => fmt_float(*one, opts.precision),
                    tuple => format!(
                        "({})",
                        tuple
                            .iter()
                            .map(|c| fmt_float(*c, opts.precision))
                            .collect::<Vec<_>>()
                            .join(", ")
                    ),
                };
                vec![abscissa, cell]
            })
            .collect();
        format!("{self}\n{}", table(&headers, &rows, opts))
    }
}

// ─── Evolution (aggregate) ──────────────────────────────────────────────────

/// Aggregate of [`SubEvolution`] — several curves, interpolated together.
///
/// Mirrors the [`NodeField`] / [`ElementField`] hierarchies: a list of
/// sub-evolution handles with the uniform [`Aggregate`] grammar (`len`,
/// indexing, iteration, `|`). All sub-evolutions carry the same value kind.
/// Interpolating the aggregate concatenates the results of its curves.
///
/// The aggregate holds no [`OutOfRange`] policy: out of range, each curve
/// applies its own, whatever the union (`a | b`) or slice it sits in.
///
/// ```
/// # use pyrucast::aggregate::Aggregate;
/// # use pyrucast::containers::evolution::{Evolution, OutOfRange, SubEvolution};
/// # use pyrucast::handle::Handle;
/// let e = Evolution::from_scalars(vec![(0.0, 20.0), (1.0, 120.0)], OutOfRange::Clamp)?;
/// assert_eq!(e.len(), 1); // a single curve here
/// assert_eq!(e.interpolate_scalars(&[("absc1", 0.5)], None)?, vec![70.0]);
/// // Two curves joined: out of range, each one follows its own policy.
/// let clamped = SubEvolution::from_scalars(vec![(0.0, 1.0), (1.0, 2.0)], OutOfRange::Clamp)?;
/// let extended = SubEvolution::from_scalars(vec![(0.0, 3.0), (1.0, 4.0)], OutOfRange::Extrapolate)?;
/// let mut both = Evolution::default();
/// both.add_sub(Handle::new(clamped))?;
/// both.add_sub(Handle::new(extended))?;
/// assert_eq!(both.interpolate_scalars(&[("absc1", 2.0)], None)?, vec![2.0, 5.0]);
/// # Ok::<(), pyrucast::PyrucastError>(())
/// ```
#[derive(Serialize, Deserialize, Default)]
pub struct Evolution {
    subs: Vec<Handle<SubEvolution>>,
}

crate::impl_aggregate!(
    Evolution,
    SubEvolution,
    sub_evolution,
    "sub-evolution(s)",
    {
        /// The `Coords` of the fields; a law of scalars holds no node.
        fn sub_coords(sub: &SubEvolution) -> Option<Handle<Coords>> {
            match &sub.values {
                Values::Scalar { .. } => None,
                Values::Node(f) => NodeField::sub_coords(&f.first()?.read()),
                Values::Element(f) => ElementField::sub_coords(&f.first()?.read()),
            }
        }

        /// Reject a sub-evolution whose value kind differs from the others', or
        /// whose fields stand on another `Coords`.
        fn check_push(&self, h: &Handle<SubEvolution>) -> Result<()> {
            if self.subs.is_empty() {
                return Ok(());
            }
            let k0 = self.subs[0].read().kind();
            let k = h.read().kind();
            if k != k0 {
                return Err(PyrucastError::Message(format!(
                    "Evolution: cannot mix {} and {} sub-evolutions",
                    k0.label(),
                    k.label()
                )));
            }
            ensure_same_coords(self.coords().ok(), Self::sub_coords(&h.read()))
        }
    }
);
crate::impl_aggregate_dump!(Evolution);

impl Evolution {
    /// Interpolate every law at uniform values, read by name: one number per
    /// curve, in curve order. The supports play no part. Errors on an empty
    /// evolution, a table of fields, or a variable the input lacks.
    ///
    /// ```
    /// # use pyrucast::aggregate::Aggregate;
    /// # use pyrucast::containers::evolution::{Evolution, OutOfRange, SubEvolution};
    /// # use pyrucast::handle::Handle;
    /// let law = |name: &str, a: f64, b: f64| -> pyrucast::Result<Handle<SubEvolution>> {
    ///     Ok(Handle::new(SubEvolution::from_scalars(vec![(20.0, a), (320.0, b)], OutOfRange::Clamp)?
    ///         .with_abscissa_types(vec!["T".into()])?
    ///         .with_ordinate_type(name.into())?))
    /// };
    /// let mut laws = Evolution::default();
    /// laws.add_sub(law("E", 210e3, 190e3)?)?;
    /// laws.add_sub(law("nu", 0.30, 0.31)?)?;
    /// let v = laws.interpolate_scalars(&[("T", 170.0)], None)?;
    /// assert!((v[0] - 200e3).abs() < 1e-6 && (v[1] - 0.305).abs() < 1e-12);
    /// # Ok::<(), pyrucast::PyrucastError>(())
    /// ```
    pub fn interpolate_scalars(
        &self,
        x: &[(&str, f64)],
        policy: Option<OutOfRange>,
    ) -> Result<Vec<f64>> {
        self.check_not_empty()?;
        self.subs
            .iter()
            .map(|h| h.read().interpolate_scalar(x, policy))
            .collect()
    }

    /// Interpolate into a whole [`NodeField`]: every table of node fields at
    /// uniform values, one zone per curve; or a node field mapped through every
    /// law like `cos`, each law reading its variables from the components
    /// named like them and writing one component, named after its ordinate —
    /// the same zones as the input. Errors as
    /// [`SubEvolution::interpolate_node_field`].
    ///
    /// ```
    /// # use pyrucast::aggregate::Aggregate;
    /// # use pyrucast::atoms::Node;
    /// # use pyrucast::containers::evolution::{Evolution, Input, OutOfRange};
    /// # use pyrucast::containers::field::SubField;
    /// # use pyrucast::containers::node_field::NodeField;
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # use pyrucast::ops::mesh;
    /// # let coords = Handle::new(Coords::new(2).unwrap());
    /// # let n: Vec<Node> = [[0.0, 0.0], [1.0, 0.0]]
    /// #     .iter().map(|p| Node::create_in(coords.clone(), p).unwrap()).collect();
    /// # let support = mesh::poi1_from_nodes(&n).unwrap();
    /// # let cold = NodeField::from_submesh(&support.get(0).unwrap(), vec!["T".into()]).unwrap();
    /// # cold.get(0).unwrap().write().set_uniform("T", 20.0).unwrap();
    /// # let hot = NodeField::from_submesh(&support.get(0).unwrap(), vec!["T".into()]).unwrap();
    /// # hot.get(0).unwrap().write().set_uniform("T", 120.0).unwrap();
    /// let mut e = Evolution::from_node_fields(&[(0.0, &cold), (1.0, &hot)], OutOfRange::Clamp)?;
    /// e.set_abscissa_types(vec!["t".into()])?;
    /// // A load at mid-course: the whole field, zone by zone.
    /// let f = e.interpolate_node_field(Input::Uniform(&[("t", 0.5)]), None)?;
    /// assert_eq!(f.get(0)?.read().value(n[0].id(), "T")?, 70.0);
    /// // A law mapped through it, like `cos`.
    /// let mut k = Evolution::from_scalars(vec![(20.0, 50.0), (120.0, 30.0)], OutOfRange::Clamp)?;
    /// k.set_abscissa_types(vec!["T".into()])?;
    /// k.set_ordinate_type("k".into())?;
    /// let kf = k.interpolate_node_field(Input::Field(&f), None)?;
    /// assert_eq!(kf.get(0)?.read().value(n[0].id(), "k")?, 40.0);
    /// # Ok::<(), pyrucast::PyrucastError>(())
    /// ```
    pub fn interpolate_node_field(
        &self,
        input: Input<'_, NodeField>,
        policy: Option<OutOfRange>,
    ) -> Result<NodeField> {
        self.check_not_empty()?;
        match input {
            Input::Uniform(x) => {
                let mut out = NodeField::default();
                for h in &self.subs {
                    let zone = h.read().interpolate_node_field(Input::Uniform(x), policy)?;
                    out.add_sub(Handle::new(zone))?;
                }
                Ok(out)
            }
            Input::Field(field) => {
                let curves = self.laws()?;
                if let Some((c, s)) = curves.iter().find_map(|c| c.support().map(|s| (c, s))) {
                    return Err(c.gauss_points_err(s));
                }
                let readings: Vec<Reading> = curves
                    .iter()
                    .map(|c| c.reading(policy))
                    .collect::<Result<_>>()?;
                let applying: Vec<&Reading> = readings.iter().collect();
                let mut out = NodeField::default();
                for z in field.iter() {
                    let zone = z.read();
                    let place = || zone.support().read().to_string();
                    let mapped = map_through(&applying, &*zone, &place)?;
                    out.add_sub(Handle::new(mapped))?;
                }
                Ok(out)
            }
        }
    }

    /// Interpolate into a whole [`ElementField`] — **one output zone per
    /// support, carrying one component per curve that applies there**:
    ///
    /// - tables of element fields at uniform values: their interpolated
    ///   values, one zone per curve;
    /// - laws at uniform values: a constant zone on each support, every law
    ///   needing one;
    /// - laws at an element field: on each input zone, the laws whose support
    ///   is that zone's, or that have none. A zone no law applies on is left
    ///   out; a law whose support no input zone lies on is refused.
    ///
    /// Two laws giving one component on one support are refused, as is a table
    /// of fields at a field.
    ///
    /// ```
    /// # use pyrucast::aggregate::Aggregate;
    /// # use pyrucast::atoms::{ElementType, Node};
    /// # use pyrucast::containers::element_field::ElementField;
    /// # use pyrucast::containers::evolution::{Evolution, Input, OutOfRange, SubEvolution};
    /// # use pyrucast::containers::field::SubField;
    /// # use pyrucast::containers::finite_element_space::FiniteElementSpace;
    /// # use pyrucast::containers::mesh::{Mesh, SubMesh};
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # let coords = Handle::new(Coords::new(2).unwrap());
    /// # let n: Vec<Node> = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]
    /// #     .iter().map(|p| Node::create_in(coords.clone(), p).unwrap()).collect();
    /// # let mut sm = SubMesh::new(coords.clone(), ElementType::TRI3);
    /// # sm.add_cell(&[n[0].id(), n[1].id(), n[2].id()]).unwrap();
    /// # let fes = FiniteElementSpace::lagrange1(&Mesh::from_submesh(sm)).unwrap();
    /// let state = ElementField::new(&fes, vec!["T".into(), "phi".into()])?;
    /// state.get(0)?.write().set_uniform("T", 260.0)?;
    /// state.get(0)?.write().set_uniform("phi", 0.5)?;
    /// // E depends on T alone, σ_y on (T, φ): two curves, two components.
    /// let e_t = SubEvolution::from_scalars(vec![(20.0, 210.0), (500.0, 170.0)], OutOfRange::Error)?
    ///     .with_abscissa_types(vec!["T".into()])?.with_ordinate_type("E".into())?;
    /// let sy = SubEvolution::from_scalars(
    ///     vec![([20.0, 0.0], 300.0), ([20.0, 1.0], 400.0), ([500.0, 0.0], 200.0), ([500.0, 1.0], 300.0)],
    ///     OutOfRange::Error)?
    ///     .with_abscissa_types(vec!["T".into(), "phi".into()])?
    ///     .with_ordinate_type("sigma_y".into())?;
    /// let mut laws = Evolution::default();
    /// laws.add_sub(Handle::new(e_t))?;
    /// laws.add_sub(Handle::new(sy))?;
    /// let mat = laws.interpolate_element_field(Input::Field(&state), None)?;
    /// let z = mat.get(0)?;
    /// assert!((z.read().value(0, 0, "E")? - 190.0).abs() < 1e-9);
    /// assert!((z.read().value(0, 0, "sigma_y")? - 300.0).abs() < 1e-9);
    /// # Ok::<(), pyrucast::PyrucastError>(())
    /// ```
    pub fn interpolate_element_field(
        &self,
        input: Input<'_, ElementField>,
        policy: Option<OutOfRange>,
    ) -> Result<ElementField> {
        self.check_not_empty()?;
        match input {
            Input::Uniform(x) => {
                if self.subs[0].read().kind() != ValueKind::Scalar {
                    let mut out = ElementField::default();
                    for h in &self.subs {
                        let zone = h
                            .read()
                            .interpolate_element_field(Input::Uniform(x), policy)?;
                        out.add_sub(Handle::new(zone))?;
                    }
                    return Ok(out);
                }
                check_unique(x)?;
                // support → (names, values), in order of first appearance.
                let mut groups: Vec<(Handle<SubFiniteElementSpace>, Vec<String>, Vec<f64>)> =
                    Vec::new();
                for h in &self.subs {
                    let c = h.read();
                    let Values::Scalar {
                        values,
                        ordinate_type,
                        support,
                    } = &c.values
                    else {
                        unreachable!("an Evolution holds one kind of value (check_push)")
                    };
                    let s = support.as_ref().ok_or_else(|| c.no_support_err())?;
                    let xc = c.read_uniform(x)?;
                    let v = c.reading(policy)?.value(values, &xc[..c.dims])?;
                    match groups.iter_mut().find(|g| g.0.same_object(s)) {
                        Some((place, names, vals)) => {
                            if names.contains(ordinate_type) {
                                return Err(two_curves_err(
                                    ordinate_type,
                                    &place.read().to_string(),
                                ));
                            }
                            names.push(ordinate_type.clone());
                            vals.push(v);
                        }
                        None => groups.push((s.clone(), vec![ordinate_type.clone()], vec![v])),
                    }
                }
                let mut out = ElementField::default();
                for (s, names, vals) in groups {
                    out.add_sub(Handle::new(SubElementField::from_uniform_per_component(
                        s, names, &vals,
                    )?))?;
                }
                Ok(out)
            }
            Input::Field(field) => {
                let curves = self.laws()?;
                for c in &curves {
                    if let Some(s) = c.support()
                        && !field.iter().any(|z| z.read().support().same_object(s))
                    {
                        return Err(c.support_not_in_input_err(s));
                    }
                }
                let readings: Vec<Reading> = curves
                    .iter()
                    .map(|c| c.reading(policy))
                    .collect::<Result<_>>()?;
                let mut out = ElementField::default();
                for z in field.iter() {
                    let zone = z.read();
                    let zs = zone.support();
                    let applying: Vec<&Reading> = readings
                        .iter()
                        .filter(|r| r.curve.support().is_none_or(|s| s.same_object(&zs)))
                        .collect();
                    if applying.is_empty() {
                        continue;
                    }
                    let mapped = map_through(&applying, &*zone, &|| zs.read().to_string())?;
                    out.add_sub(Handle::new(mapped))?;
                }
                Ok(out)
            }
        }
    }

    /// The laws of this evolution, read in place — what maps a field. Errors
    /// on a field-valued evolution.
    fn laws(&self) -> Result<Vec<ReadGuard<SubEvolution>>> {
        self.subs
            .iter()
            .map(|h| {
                let sub = h.read();
                if sub.kind() != ValueKind::Scalar {
                    return Err(field_at_field_err());
                }
                Ok(sub)
            })
            .collect()
    }

    fn check_not_empty(&self) -> Result<()> {
        if self.subs.is_empty() {
            return Err(PyrucastError::Message(
                "Evolution: cannot interpolate an empty evolution".into(),
            ));
        }
        Ok(())
    }

    /// Each law once per subspace of `fespace`, on that subspace — one law per
    /// material when `fespace` is a model's. Errors on a table of fields, or a
    /// law that already has a support.
    ///
    /// ```
    /// # use pyrucast::aggregate::Aggregate;
    /// # use pyrucast::atoms::{ElementType, Node};
    /// # use pyrucast::containers::evolution::{Evolution, OutOfRange};
    /// # use pyrucast::containers::finite_element_space::FiniteElementSpace;
    /// # use pyrucast::containers::mesh::{Mesh, SubMesh};
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # let coords = Handle::new(Coords::new(2).unwrap());
    /// # let n: Vec<Node> = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]
    /// #     .iter().map(|p| Node::create_in(coords.clone(), p).unwrap()).collect();
    /// # let mut tri = SubMesh::new(coords.clone(), ElementType::TRI3);
    /// # tri.add_cell(&[n[0].id(), n[1].id(), n[2].id()]).unwrap();
    /// # let mut qua = SubMesh::new(coords.clone(), ElementType::QUA4);
    /// # qua.add_cell(&[n[0].id(), n[1].id(), n[3].id(), n[2].id()]).unwrap();
    /// # let mut mesh = Mesh::empty();
    /// # mesh.add_sub(Handle::new(tri)).unwrap();
    /// # mesh.add_sub(Handle::new(qua)).unwrap();
    /// # let fes = FiniteElementSpace::lagrange1(&mesh).unwrap();
    /// let law = Evolution::from_scalars(vec![(20.0, 210e3), (320.0, 190e3)], OutOfRange::Clamp)?;
    /// let on_both = law.with_support(&fes)?;
    /// assert_eq!(on_both.len(), 2); // one curve per subspace
    /// assert!(on_both.with_support(&fes).is_err()); // already placed
    /// # Ok::<(), pyrucast::PyrucastError>(())
    /// ```
    pub fn with_support(&self, fespace: &FiniteElementSpace) -> Result<Evolution> {
        let mut out = Evolution::default();
        for h in &self.subs {
            let c = (*h.read()).clone();
            match &c.values {
                Values::Scalar { support: None, .. } => {}
                Values::Scalar {
                    support: Some(_), ..
                } => {
                    return Err(PyrucastError::Message(format!(
                        "Evolution::with_support: {} already has a support",
                        c.label()
                    )))
                }
                Values::Node(_) | Values::Element(_) => {
                    return Err(PyrucastError::Message(
                        "Evolution::with_support: a table of fields lies on its fields' support"
                            .into(),
                    ))
                }
            }
            for s in fespace.iter() {
                out.add_sub(Handle::new(c.clone().with_support(Some(s.clone()))?))?;
            }
        }
        Ok(out)
    }

    /// The variable names of the **first** sub-evolution — one per variable,
    /// empty for an empty evolution. The curves of one evolution may read
    /// different variables (`E(T)` beside `σ_y(T, φ)`): each keeps its own,
    /// see [`SubEvolution::abscissa_types`].
    ///
    /// ```
    /// # use pyrucast::containers::evolution::{Evolution, OutOfRange};
    /// let mut e = Evolution::from_scalars(vec![(0.0, 1.0), (1.0, 2.0)], OutOfRange::Clamp)?;
    /// assert_eq!(e.abscissa_types(), ["absc1"]);
    /// e.set_abscissa_types(vec!["time".into()])?;
    /// assert_eq!(e.abscissa_types(), ["time"]);
    /// # Ok::<(), pyrucast::PyrucastError>(())
    /// ```
    pub fn abscissa_types(&self) -> Vec<String> {
        match self.subs.first() {
            Some(h) => h.read().abscissa_types().to_vec(),
            None => Vec::new(),
        }
    }

    /// What the first law gives; `None` for a table of fields or an empty
    /// evolution.
    ///
    /// ```
    /// # use pyrucast::containers::evolution::{Evolution, OutOfRange};
    /// let mut e = Evolution::from_scalars(vec![(20.0, 210e3), (300.0, 180e3)], OutOfRange::Clamp)?;
    /// assert_eq!(e.ordinate_type(), Some("value".into()));
    /// e.set_ordinate_type("young".into())?;
    /// assert_eq!(e.ordinate_type(), Some("young".into()));
    /// # Ok::<(), pyrucast::PyrucastError>(())
    /// ```
    pub fn ordinate_type(&self) -> Option<String> {
        self.subs
            .first()
            .and_then(|h| h.read().ordinate_type().map(str::to_string))
    }

    /// Name the variables of **every** sub-evolution — one name per variable.
    /// Errors if a curve has another number of variables.
    ///
    /// ```
    /// # use pyrucast::aggregate::Aggregate;
    /// # use pyrucast::atoms::Node;
    /// # use pyrucast::containers::evolution::{Evolution, OutOfRange};
    /// # use pyrucast::containers::field::SubField;
    /// # use pyrucast::containers::node_field::NodeField;
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # use pyrucast::ops::mesh;
    /// # let coords = Handle::new(Coords::new(2).unwrap());
    /// # let n: Vec<Node> = [[0.0, 0.0], [1.0, 0.0]]
    /// #     .iter().map(|p| Node::create_in(coords.clone(), p).unwrap()).collect();
    /// # let support = mesh::poi1_from_nodes(&n).unwrap();
    /// # let cold = NodeField::from_submesh(&support.get(0).unwrap(), vec!["T".into()]).unwrap();
    /// # let hot = NodeField::from_submesh(&support.get(0).unwrap(), vec!["T".into()]).unwrap();
    /// // The name is set on **all** the zones at once.
    /// let mut e = Evolution::from_node_fields(&[(0.0, &cold), (1.0, &hot)], OutOfRange::Clamp)?;
    /// e.set_abscissa_types(vec!["t".into()])?;
    /// assert_eq!(e.abscissa_types(), ["t"]);
    /// # Ok::<(), pyrucast::PyrucastError>(())
    /// ```
    pub fn set_abscissa_types(&mut self, types: Vec<String>) -> Result<()> {
        for h in &self.subs {
            h.write().set_abscissa_types(types.clone())?;
        }
        Ok(())
    }

    /// Name what **every** law gives. Errors on a field-valued evolution.
    ///
    /// ```
    /// # use pyrucast::aggregate::Aggregate;
    /// # use pyrucast::atoms::Node;
    /// # use pyrucast::containers::evolution::{Evolution, OutOfRange};
    /// # use pyrucast::containers::node_field::NodeField;
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # use pyrucast::ops::mesh;
    /// # let coords = Handle::new(Coords::new(2).unwrap());
    /// # let n: Vec<Node> = [[0.0, 0.0], [1.0, 0.0]]
    /// #     .iter().map(|p| Node::create_in(coords.clone(), p).unwrap()).collect();
    /// # let support = mesh::poi1_from_nodes(&n).unwrap();
    /// # let cold = NodeField::from_submesh(&support.get(0).unwrap(), vec!["T".into()]).unwrap();
    /// # let hot = NodeField::from_submesh(&support.get(0).unwrap(), vec!["T".into()]).unwrap();
    /// let mut e = Evolution::from_scalars(vec![(0.0, 1.0), (1.0, 2.0)], OutOfRange::Clamp)?;
    /// e.set_ordinate_type("young".into())?;
    /// // On an evolution of fields, the components name the values.
    /// let mut fields = Evolution::from_node_fields(&[(0.0, &cold), (1.0, &hot)], OutOfRange::Clamp)?;
    /// assert!(fields.set_ordinate_type("young".into()).is_err());
    /// # Ok::<(), pyrucast::PyrucastError>(())
    /// ```
    pub fn set_ordinate_type(&mut self, t: String) -> Result<()> {
        for h in &self.subs {
            h.write().set_ordinate_type(t.clone())?;
        }
        Ok(())
    }

    /// A new evolution where every curve reading `from` reads `to`; the other
    /// curves are shared as they are, and `self` keeps its names. Errors if no
    /// curve reads `from`, or one that does already reads `to`.
    ///
    /// ```
    /// # use pyrucast::containers::evolution::{Evolution, OutOfRange};
    /// let e = Evolution::from_scalars(vec![(0.0, 1.0), (1.0, 2.0)], OutOfRange::Clamp)?;
    /// let in_time = e.rename_abscissa("absc1", "t")?;
    /// assert_eq!((e.abscissa_types(), in_time.abscissa_types()), (vec!["absc1".to_string()], vec!["t".to_string()]));
    /// assert!(e.rename_abscissa("T", "t").is_err());
    /// # Ok::<(), pyrucast::PyrucastError>(())
    /// ```
    pub fn rename_abscissa(&self, from: &str, to: &str) -> Result<Evolution> {
        let mut out = Evolution::default();
        let mut renamed = false;
        for h in &self.subs {
            let new = {
                let c = h.read();
                if c.abscissa_type.iter().any(|n| n == from) {
                    Some(c.rename_abscissa(from, to)?)
                } else {
                    None
                }
            };
            match new {
                Some(c) => {
                    renamed = true;
                    out.add_sub(Handle::new(c))?;
                }
                None => out.add_sub(h.clone())?,
            }
        }
        if !renamed {
            return Err(PyrucastError::Message(format!(
                "rename_abscissa: no curve reads '{from}'"
            )));
        }
        Ok(out)
    }

    /// The aggregate's value kind (taken from the first sub-evolution).
    /// Errors if the evolution is empty.
    ///
    /// ```
    /// # use pyrucast::containers::evolution::{Evolution, OutOfRange, ValueKind};
    /// let e = Evolution::from_scalars(vec![(0.0, 20.0), (1.0, 120.0)], OutOfRange::Clamp)?;
    /// assert_eq!(e.kind()?, ValueKind::Scalar);
    /// # Ok::<(), pyrucast::PyrucastError>(())
    /// ```
    pub fn kind(&self) -> Result<ValueKind> {
        if self.subs.is_empty() {
            return Err(PyrucastError::Message("Evolution: empty evolution".into()));
        }
        Ok(self.subs[0].read().kind())
    }

    /// The abscissa grid **shared** by every sub-evolution, validated to be
    /// identical across zones (a global frame slider requires it). Errors on
    /// an empty evolution or mismatched grids.
    ///
    /// ```
    /// # use pyrucast::aggregate::Aggregate;
    /// # use pyrucast::atoms::Node;
    /// # use pyrucast::containers::evolution::{Evolution, OutOfRange};
    /// # use pyrucast::containers::node_field::NodeField;
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # use pyrucast::ops::mesh;
    /// # let coords = Handle::new(Coords::new(2).unwrap());
    /// # let n: Vec<Node> = [[0.0, 0.0], [1.0, 0.0]]
    /// #     .iter().map(|p| Node::create_in(coords.clone(), p).unwrap()).collect();
    /// # let support = mesh::poi1_from_nodes(&n).unwrap();
    /// # let cold = NodeField::from_submesh(&support.get(0).unwrap(), vec!["T".into()]).unwrap();
    /// # let hot = NodeField::from_submesh(&support.get(0).unwrap(), vec!["T".into()]).unwrap();
    /// let e = Evolution::from_node_fields(&[(0.0, &cold), (1.0, &hot)], OutOfRange::Clamp)?;
    /// // A grid common to every zone — what a frame slider requires.
    /// assert_eq!(e.shared_abscissas()?, vec![0.0, 1.0]);
    /// # Ok::<(), pyrucast::PyrucastError>(())
    /// ```
    pub fn shared_abscissas(&self) -> Result<Vec<f64>> {
        if self.subs.is_empty() {
            return Err(PyrucastError::Message("Evolution: empty evolution".into()));
        }
        if self.subs.iter().any(|h| h.read().dims() != 1) {
            return Err(PyrucastError::Message(
                "Evolution: a table of several variables has no frame sequence".into(),
            ));
        }
        let first = self.subs[0].read().abscissas().to_vec();
        for h in &self.subs[1..] {
            if h.read().abscissas() != first.as_slice() {
                return Err(PyrucastError::Message(
                    "Evolution: sub-evolutions have different abscissa grids — \
                     a frame index is ambiguous"
                        .into(),
                ));
            }
        }
        Ok(first)
    }

    /// Number of tabulated frames (length of the shared abscissa grid).
    ///
    /// ```
    /// # use pyrucast::containers::evolution::{Evolution, OutOfRange};
    /// let e = Evolution::from_scalars(vec![(0.0, 20.0), (1.0, 120.0)], OutOfRange::Clamp)?;
    /// assert_eq!(e.frame_count()?, 2);
    /// # Ok::<(), pyrucast::PyrucastError>(())
    /// ```
    pub fn frame_count(&self) -> Result<usize> {
        Ok(self.shared_abscissas()?.len())
    }

    /// Regroup the `k`-th tabulated node sub-field of every zone into a
    /// [`NodeField`] — the tabulated fields themselves, shared, not copies.
    /// Errors if the values are not node fields, or `k` is out of range.
    ///
    /// ```
    /// # use pyrucast::aggregate::Aggregate;
    /// # use pyrucast::atoms::Node;
    /// # use pyrucast::containers::evolution::{Evolution, OutOfRange};
    /// # use pyrucast::containers::field::SubField;
    /// # use pyrucast::containers::node_field::NodeField;
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # use pyrucast::ops::mesh;
    /// # let coords = Handle::new(Coords::new(2).unwrap());
    /// # let n: Vec<Node> = [[0.0, 0.0], [1.0, 0.0]]
    /// #     .iter().map(|p| Node::create_in(coords.clone(), p).unwrap()).collect();
    /// # let support = mesh::poi1_from_nodes(&n).unwrap();
    /// # let cold = NodeField::from_submesh(&support.get(0).unwrap(), vec!["T".into()]).unwrap();
    /// # cold.get(0).unwrap().write().set_uniform("T", 20.0).unwrap();
    /// # let hot = NodeField::from_submesh(&support.get(0).unwrap(), vec!["T".into()]).unwrap();
    /// # hot.get(0).unwrap().write().set_uniform("T", 120.0).unwrap();
    /// let e = Evolution::from_node_fields(&[(0.0, &cold), (1.0, &hot)], OutOfRange::Clamp)?;
    /// // The tabulated frame k, regrouped into a multi-zone field.
    /// let f = e.node_frame(1)?;
    /// assert_eq!(f.get(0)?.read().value(n[0].id(), "T")?, 120.0);
    /// assert!(f.get(0)?.same_object(&hot.get(0)?)); // the field itself
    /// # Ok::<(), pyrucast::PyrucastError>(())
    /// ```
    pub fn node_frame(&self, k: usize) -> Result<NodeField> {
        let mut field = NodeField::default();
        for h in &self.subs {
            let zone = match h.read().values() {
                Values::Node(fields) => fields
                    .get(k)
                    .cloned()
                    .ok_or_else(|| frame_err(k, fields.len()))?,
                _ => {
                    return Err(PyrucastError::Message(
                        "Evolution: expected node-field values".into(),
                    ))
                }
            };
            field.add_sub(zone)?;
        }
        Ok(field)
    }

    /// Regroup the `k`-th tabulated element sub-field of every zone into an
    /// [`ElementField`] — see [`Evolution::node_frame`].
    ///
    /// ```
    /// # use pyrucast::aggregate::Aggregate;
    /// # use pyrucast::atoms::{ElementType, Node};
    /// # use pyrucast::containers::element_field::ElementField;
    /// # use pyrucast::containers::evolution::{Evolution, OutOfRange};
    /// # use pyrucast::containers::field::SubField;
    /// # use pyrucast::containers::finite_element_space::FiniteElementSpace;
    /// # use pyrucast::containers::mesh::{Mesh, SubMesh};
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # let coords = Handle::new(Coords::new(2).unwrap());
    /// # let n: Vec<Node> = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]
    /// #     .iter().map(|p| Node::create_in(coords.clone(), p).unwrap()).collect();
    /// # let mut sm = SubMesh::new(coords.clone(), ElementType::TRI3);
    /// # sm.add_cell(&[n[0].id(), n[1].id(), n[2].id()]).unwrap();
    /// # let fes = FiniteElementSpace::lagrange1(&Mesh::from_submesh(sm)).unwrap();
    /// # let make = |v: f64| {
    /// #     let f = ElementField::new(&fes, vec!["T".into()]).unwrap();
    /// #     f.get(0).unwrap().write().set_uniform("T", v).unwrap();
    /// #     f
    /// # };
    /// # let (cold, hot) = (make(20.0), make(120.0));
    /// let e = Evolution::from_element_fields(&[(0.0, &cold), (1.0, &hot)], OutOfRange::Clamp)?;
    /// let f = e.element_frame(1)?;
    /// assert_eq!(f.get(0)?.read().value(0, 0, "T")?, 120.0);
    /// # Ok::<(), pyrucast::PyrucastError>(())
    /// ```
    pub fn element_frame(&self, k: usize) -> Result<ElementField> {
        let mut field = ElementField::default();
        for h in &self.subs {
            let zone = match h.read().values() {
                Values::Element(fields) => fields
                    .get(k)
                    .cloned()
                    .ok_or_else(|| frame_err(k, fields.len()))?,
                _ => {
                    return Err(PyrucastError::Message(
                        "Evolution: expected element-field values".into(),
                    ))
                }
            };
            field.add_sub(zone)?;
        }
        Ok(field)
    }

    /// One labelled `(abscissa, value)` series per sub-evolution — for a
    /// scalar X-Y plot. Errors if the values are not scalars.
    ///
    /// ```
    /// # use pyrucast::containers::evolution::{Evolution, OutOfRange};
    /// let e = Evolution::from_scalars(vec![(0.0, 20.0), (1.0, 120.0)], OutOfRange::Clamp)?;
    /// // One labelled series per zone, ready for an X-Y plot.
    /// let series = e.scalar_series_set()?;
    /// assert_eq!(series[0].0, "value"); // "zone i" as soon as there are several
    /// assert_eq!(series[0].1, vec![(0.0, 20.0), (1.0, 120.0)]);
    /// # Ok::<(), pyrucast::PyrucastError>(())
    /// ```
    pub fn scalar_series_set(&self) -> Result<ScalarSeriesSet> {
        let mut out = Vec::with_capacity(self.subs.len());
        for (i, h) in self.subs.iter().enumerate() {
            let label = if self.subs.len() == 1 {
                "value".to_string()
            } else {
                format!("zone {i}")
            };
            out.push((label, h.read().scalar_series()?));
        }
        Ok(out)
    }

    /// Plot the evolution.
    ///
    /// - **scalar** evolution → an X-Y curve (one line per zone) ;
    /// - **field** evolution → the field rendered like [`crate::containers::mesh::Mesh::plot`],
    ///   with a frame slider (interactive) picking the tabulated value.
    ///
    /// `save=Some(path)` writes a PNG/SVG (a single `frame`, default = last for
    /// fields); `save=None` opens the interactive window. `mesh` supplies the
    /// surface for field evolutions (node frames default to a point cloud;
    /// element frames reconstruct their FE support when no mesh is given).
    /// `title` names the figure: above a curve, below a field frame or as the
    /// window title, as for [`crate::containers::mesh::Mesh::plot`]. The axes
    /// are labelled with the variable's and the ordinate's names unless the
    /// caller gives others.
    ///
    /// Errors when node fields stand on another `Coords` than `mesh`
    /// ("mismatched Coords"), before any window opens.
    #[cfg(feature = "viz")]
    #[allow(clippy::too_many_arguments)]
    pub fn plot(
        &self,
        view: crate::viz::View,
        save: Option<&std::path::Path>,
        mesh: Option<&crate::containers::mesh::Mesh>,
        component: Option<&str>,
        scale: crate::viz::ColorScale,
        smooth: usize,
        frame: Option<usize>,
        x_label: Option<&str>,
        y_label: Option<&str>,
        title: Option<&str>,
    ) -> Result<()> {
        let abscissa_label = match x_label {
            Some(s) => s.to_string(),
            None => self.abscissa_types().join(", "),
        };
        match self.kind()? {
            ValueKind::Scalar => {
                let y = match y_label {
                    Some(s) => s.to_string(),
                    None => self.ordinate_type().unwrap_or_default(),
                };
                crate::viz::render_curve(
                    self.scalar_series_set()?,
                    &abscissa_label,
                    &y,
                    title.unwrap_or(""),
                    view,
                    save,
                )
            }
            ValueKind::Node => {
                let abscissas = self.shared_abscissas()?;
                let frames: Vec<crate::viz::FrameField> = (0..abscissas.len())
                    .map(|k| Ok(crate::viz::FrameField::Node(self.node_frame(k)?)))
                    .collect::<Result<_>>()?;
                crate::viz::render_evolution_field(
                    mesh,
                    &frames,
                    &abscissas,
                    &abscissa_label,
                    component,
                    scale,
                    smooth,
                    frame,
                    view,
                    save,
                    title,
                )
            }
            ValueKind::Element => {
                let abscissas = self.shared_abscissas()?;
                let frames: Vec<crate::viz::FrameField> = (0..abscissas.len())
                    .map(|k| Ok(crate::viz::FrameField::Element(self.element_frame(k)?)))
                    .collect::<Result<_>>()?;
                // No mesh given → draw on the element field's own FE support.
                let reconstructed = match (mesh, frames.first()) {
                    (None, Some(crate::viz::FrameField::Element(ef))) => {
                        Some(element_support_mesh(ef)?)
                    }
                    _ => None,
                };
                let geom = mesh.or(reconstructed.as_ref());
                crate::viz::render_evolution_field(
                    geom,
                    &frames,
                    &abscissas,
                    &abscissa_label,
                    component,
                    scale,
                    smooth,
                    frame,
                    view,
                    save,
                    title,
                )
            }
        }
    }

    /// Build a single-curve scalar `Evolution` from `(abscissa, number)`
    /// samples — see [`SubEvolution::from_scalars`].
    ///
    /// ```
    /// # use pyrucast::aggregate::Aggregate;
    /// # use pyrucast::containers::evolution::{Evolution, OutOfRange};
    /// let e = Evolution::from_scalars(vec![(0.0, 20.0), (1.0, 120.0)], OutOfRange::Clamp)?;
    /// assert_eq!(e.len(), 1); // a single curve
    /// # Ok::<(), pyrucast::PyrucastError>(())
    /// ```
    pub fn from_scalars<A: Abscissa>(
        samples: Vec<(A, f64)>,
        out_of_range: OutOfRange,
    ) -> Result<Self> {
        Ok(Evolution {
            subs: vec![Handle::new(SubEvolution::from_scalars(
                samples,
                out_of_range,
            )?)],
        })
    }

    /// Build an `Evolution` from whole node fields tabulated at each abscissa
    /// (time-major). The fields are **transposed** into one curve per
    /// sub-field: the zones of every step are grouped by support and
    /// components, and each group is a curve tabulated at the abscissas of the
    /// steps that carry it — a zone may appear or end at any step. The zones
    /// are **shared**, not copied. Every curve takes `out_of_range` as its
    /// policy.
    ///
    /// ```
    /// # use pyrucast::aggregate::Aggregate;
    /// # use pyrucast::atoms::Node;
    /// # use pyrucast::containers::evolution::{Evolution, OutOfRange};
    /// # use pyrucast::containers::node_field::NodeField;
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # use pyrucast::ops::mesh;
    /// # let coords = Handle::new(Coords::new(2).unwrap());
    /// # let n: Vec<Node> = [[0.0, 0.0], [1.0, 0.0]]
    /// #     .iter().map(|p| Node::create_in(coords.clone(), p).unwrap()).collect();
    /// # let support = mesh::poi1_from_nodes(&n).unwrap();
    /// # let cold = NodeField::from_submesh(&support.get(0).unwrap(), vec!["T".into()]).unwrap();
    /// # let hot = NodeField::from_submesh(&support.get(0).unwrap(), vec!["T".into()]).unwrap();
    /// // The fields are given **by date**; the evolution transposes them into
    /// // one curve per zone, matched across dates by support and components.
    /// let e = Evolution::from_node_fields(&[(0.0, &cold), (1.0, &hot)], OutOfRange::Clamp)?;
    /// assert_eq!(e.len(), cold.len());
    /// assert_eq!(e.frame_count()?, 2);
    /// # Ok::<(), pyrucast::PyrucastError>(())
    /// ```
    pub fn from_node_fields<A: Abscissa + Clone>(
        samples: &[(A, &NodeField)],
        out_of_range: OutOfRange,
    ) -> Result<Self> {
        transposed(samples, "from_node_fields", |curve| {
            SubEvolution::from_node_fields(curve, out_of_range)
        })
    }

    /// Build an `Evolution` from whole element fields tabulated at each
    /// abscissa (time-major). Transposed into one curve per sub-field, grouped
    /// across steps by FE subspace and components — see
    /// [`Evolution::from_node_fields`].
    ///
    /// ```
    /// # use pyrucast::aggregate::Aggregate;
    /// # use pyrucast::atoms::{ElementType, Node};
    /// # use pyrucast::containers::element_field::ElementField;
    /// # use pyrucast::containers::evolution::{Evolution, OutOfRange};
    /// # use pyrucast::containers::field::SubField;
    /// # use pyrucast::containers::finite_element_space::FiniteElementSpace;
    /// # use pyrucast::containers::mesh::{Mesh, SubMesh};
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # let coords = Handle::new(Coords::new(2).unwrap());
    /// # let n: Vec<Node> = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]
    /// #     .iter().map(|p| Node::create_in(coords.clone(), p).unwrap()).collect();
    /// # let mut sm = SubMesh::new(coords.clone(), ElementType::TRI3);
    /// # sm.add_cell(&[n[0].id(), n[1].id(), n[2].id()]).unwrap();
    /// # let fes = FiniteElementSpace::lagrange1(&Mesh::from_submesh(sm)).unwrap();
    /// # let make = |v: f64| {
    /// #     let f = ElementField::new(&fes, vec!["T".into()]).unwrap();
    /// #     f.get(0).unwrap().write().set_uniform("T", v).unwrap();
    /// #     f
    /// # };
    /// # let (cold, hot) = (make(20.0), make(120.0));
    /// // Element fields transpose like nodal fields: one curve per zone,
    /// // matched by its FE subspace and components.
    /// let e = Evolution::from_element_fields(&[(0.0, &cold), (1.0, &hot)], OutOfRange::Clamp)?;
    /// assert_eq!(e.frame_count()?, 2);
    /// # Ok::<(), pyrucast::PyrucastError>(())
    /// ```
    pub fn from_element_fields<A: Abscissa + Clone>(
        samples: &[(A, &ElementField)],
        out_of_range: OutOfRange,
    ) -> Result<Self> {
        transposed(samples, "from_element_fields", |curve| {
            SubEvolution::from_element_fields(curve, out_of_range)
        })
    }
}

fn frame_err(k: usize, len: usize) -> PyrucastError {
    PyrucastError::Message(format!("Evolution: frame {k} out of range (len={len})"))
}

/// Reconstruct the surface [`crate::containers::mesh::Mesh`] backing an
/// element field, from each zone's FE support sub-mesh — so an element-field
/// evolution can be plotted without the user re-supplying the geometry.
#[cfg(feature = "viz")]
fn element_support_mesh(field: &ElementField) -> Result<crate::containers::mesh::Mesh> {
    let mut mesh = crate::containers::mesh::Mesh::empty();
    for h in field.iter() {
        let sub = h.read();
        let fes = sub.support().read();
        mesh.add_sub(fes.submesh())?;
    }
    Ok(mesh)
}

/// Whole fields tabulated at each abscissa (time-major), transposed into one
/// curve per sub-field: the zones of every step are grouped by support and
/// components, in order of first appearance, and each group is a curve
/// tabulated at the abscissas of the steps that carry it. The zones are shared.
fn transposed<A, F>(
    samples: &[(A, &F)],
    what: &str,
    curve: impl Fn(Vec<(A, Handle<F::Sub>)>) -> Result<SubEvolution>,
) -> Result<Evolution>
where
    A: Abscissa + Clone,
    F: Aggregate,
    F::Sub: SubField,
{
    if samples.is_empty() {
        return Err(PyrucastError::Message(format!(
            "Evolution::{what}: no sample"
        )));
    }
    let mut groups: Vec<Vec<(A, Handle<F::Sub>)>> = Vec::new();
    for (x, field) in samples {
        for zone in field.iter() {
            // Read once, the guard dropped before a group's first zone is
            // read: a field tabulated at two abscissas is one handle.
            let (support, components) = {
                let z = zone.read();
                (z.support(), z.components().to_vec())
            };
            let same = |group: &Vec<(A, Handle<F::Sub>)>| {
                let first = group[0].1.read();
                first.support().same_object(&support) && first.components() == components
            };
            match groups.iter_mut().find(|g| same(g)) {
                Some(group) => group.push((x.clone(), zone.clone())),
                None => groups.push(vec![(x.clone(), zone.clone())]),
            }
        }
    }
    Ok(Evolution {
        subs: groups
            .into_iter()
            .map(|tabulated| curve(tabulated).map(Handle::new))
            .collect::<Result<_>>()?,
    })
}

// ─── Archive ────────────────────────────────────────────────────────────────

impl crate::archive::Archivable for SubEvolution {
    const TAG: &'static str = "SubEvolution";
}

impl crate::archive::Archivable for Evolution {
    const TAG: &'static str = "Evolution";
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::atoms::{ElementType, Node};
    use crate::containers::mesh::{Mesh, SubMesh};
    use crate::coords::Coords;
    use crate::handle::Handle;

    fn scalar_curve(samples: &[(f64, f64)], oor: OutOfRange) -> SubEvolution {
        SubEvolution::from_scalars(samples.to_vec(), oor).unwrap()
    }

    /// The single default variable at `v`.
    fn at(v: f64) -> [(&'static str, f64); 1] {
        [("absc1", v)]
    }

    /// A POI1 support over `n` nodes on a fresh 1-D Coords.
    fn poi1(n: usize) -> Handle<SubMesh> {
        let coords = Handle::new(Coords::new(1).unwrap());
        let mut sm = SubMesh::new(coords.clone(), ElementType::POI1);
        for i in 0..n {
            let nd = Node::create_in(coords.clone(), &[i as f64]).unwrap();
            sm.add_cell(&[nd.id()]).unwrap();
        }
        Handle::new(sm)
    }

    fn node_field(sm: &Handle<SubMesh>, vals: &[f64]) -> SubNodeField {
        let mut f = SubNodeField::from_poi1(sm, vec!["T".into()]).unwrap();
        for (i, &v) in vals.iter().enumerate() {
            f.set(i, 0, v).unwrap();
        }
        f
    }

    /// An FE space of `n` subspaces, one TRI3 cell each.
    fn subspaces(n: usize) -> FiniteElementSpace {
        let coords = Handle::new(Coords::new(2).unwrap());
        let mut mesh = Mesh::empty();
        for _ in 0..n {
            let p: Vec<Node> = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]
                .iter()
                .map(|x| Node::create_in(coords.clone(), x).unwrap())
                .collect();
            let mut sm = SubMesh::new(coords.clone(), ElementType::TRI3);
            sm.add_cell(&[p[0].id(), p[1].id(), p[2].id()]).unwrap();
            mesh.add_sub(Handle::new(sm)).unwrap();
        }
        FiniteElementSpace::lagrange1(&mesh).unwrap()
    }

    /// A law of `T`, from 20 to 320.
    fn law(
        name: &str,
        (a, b): (f64, f64),
        support: Option<Handle<SubFiniteElementSpace>>,
    ) -> Handle<SubEvolution> {
        Handle::new(
            SubEvolution::from_scalars(vec![(20.0, a), (320.0, b)], OutOfRange::Clamp)
                .unwrap()
                .with_abscissa_types(vec!["T".into()])
                .unwrap()
                .with_ordinate_type(name.into())
                .unwrap()
                .with_support(support)
                .unwrap(),
        )
    }

    /// The worked example: steel on `S_a`, copper on `S_c`, `E` and `ν` of `T`.
    fn two_materials(fes: &FiniteElementSpace) -> Evolution {
        let (sa, sc) = (fes.get(0).unwrap(), fes.get(1).unwrap());
        let mut laws = Evolution::default();
        laws.add_sub(law("E", (210e3, 190e3), Some(sa.clone())))
            .unwrap();
        laws.add_sub(law("nu", (0.30, 0.31), Some(sa))).unwrap();
        laws.add_sub(law("E", (120e3, 100e3), Some(sc.clone())))
            .unwrap();
        laws.add_sub(law("nu", (0.34, 0.36), Some(sc))).unwrap();
        laws
    }

    /// `T` at every Gauss point of every subspace of `fes`.
    fn temperature(fes: &FiniteElementSpace, t: f64) -> ElementField {
        let f = ElementField::new(fes, vec!["T".into()]).unwrap();
        for z in f.iter() {
            z.write().set_uniform("T", t).unwrap();
        }
        f
    }

    /// The zone of `field` on `s`, and its `(E, ν)` at the first Gauss point.
    fn e_nu_on(field: &ElementField, s: &Handle<SubFiniteElementSpace>) -> (f64, f64) {
        let z = field
            .iter()
            .find(|z| z.read().support().same_object(s))
            .expect("a zone on that subspace");
        let z = z.read();
        (z.value(0, 0, "E").unwrap(), z.value(0, 0, "nu").unwrap())
    }

    fn close(a: (f64, f64), b: (f64, f64)) -> bool {
        (a.0 - b.0).abs() < 1e-6 && (a.1 - b.1).abs() < 1e-12
    }

    #[test]
    fn scalar_interpolation_midpoint_and_exact() {
        let se = scalar_curve(&[(0.0, 10.0), (1.0, 20.0)], OutOfRange::Error);
        assert_eq!(se.interpolate_scalar(&at(0.5), None).unwrap(), 15.0);
        assert_eq!(se.interpolate_scalar(&at(0.0), None).unwrap(), 10.0);
        assert_eq!(se.interpolate_scalar(&at(1.0), None).unwrap(), 20.0);
        assert_eq!(se.interpolate_scalar(&at(0.25), None).unwrap(), 12.5);
    }

    #[test]
    fn samples_are_sorted_and_duplicates_rejected() {
        // Unsorted input is sorted on construction.
        let se = scalar_curve(&[(2.0, 30.0), (0.0, 10.0), (1.0, 20.0)], OutOfRange::Error);
        assert_eq!(se.abscissas(), &[0.0, 1.0, 2.0]);
        assert_eq!(se.interpolate_scalar(&at(1.5), None).unwrap(), 25.0);
        // Duplicate abscissa is rejected.
        assert!(
            SubEvolution::from_scalars(vec![(0.0, 1.0), (0.0, 2.0)], OutOfRange::Error).is_err()
        );
    }

    #[test]
    fn out_of_range_policies() {
        let se = scalar_curve(&[(0.0, 10.0), (1.0, 20.0)], OutOfRange::Error);
        let v = |x: f64, p: Option<OutOfRange>| se.interpolate_scalar(&at(x), p);
        // Default Error policy.
        assert!(v(2.0, None).is_err());
        assert!(v(-1.0, None).is_err());
        // Clamp → endpoints.
        assert_eq!(v(2.0, Some(OutOfRange::Clamp)).unwrap(), 20.0);
        assert_eq!(v(-1.0, Some(OutOfRange::Clamp)).unwrap(), 10.0);
        // Extrapolate → linear extension (slope 10/unit).
        assert_eq!(v(2.0, Some(OutOfRange::Extrapolate)).unwrap(), 30.0);
        assert_eq!(v(-1.0, Some(OutOfRange::Extrapolate)).unwrap(), 0.0);
    }

    #[test]
    fn stored_policy_used_and_overridable() {
        let se = scalar_curve(&[(0.0, 10.0), (1.0, 20.0)], OutOfRange::Clamp);
        // Stored Clamp used when no override.
        assert_eq!(se.interpolate_scalar(&at(2.0), None).unwrap(), 20.0);
        // Call-time Error overrides the stored Clamp.
        assert!(se
            .interpolate_scalar(&at(2.0), Some(OutOfRange::Error))
            .is_err());
    }

    #[test]
    fn node_field_interpolation_blends_per_node() {
        let sm = poi1(2);
        let a = Handle::new(node_field(&sm, &[0.0, 10.0]));
        let b = Handle::new(node_field(&sm, &[2.0, 20.0]));
        let se =
            SubEvolution::from_node_fields(vec![(0.0, a), (1.0, b)], OutOfRange::Error).unwrap();
        let f = se
            .interpolate_node_field(Input::Uniform(&at(0.5)), None)
            .unwrap();
        assert_eq!(f.get(0, 0).unwrap(), 1.0); // (0 + 2)/2
        assert_eq!(f.get(1, 0).unwrap(), 15.0); // (10 + 20)/2
    }

    #[test]
    fn node_values_on_different_supports_rejected() {
        let a = Handle::new(node_field(&poi1(2), &[0.0, 0.0]));
        let b = Handle::new(node_field(&poi1(2), &[1.0, 1.0])); // different support
        assert!(SubEvolution::from_node_fields(
            vec![(0.0, a.clone()), (1.0, b)],
            OutOfRange::Error
        )
        .is_err());
        // Same support, other components: refused as well, by name.
        let sm = a.read().support();
        let other = Handle::new(SubNodeField::from_poi1(&sm, vec!["phi".into()]).unwrap());
        assert!(
            SubEvolution::from_node_fields(vec![(0.0, a), (1.0, other)], OutOfRange::Error)
                .is_err()
        );
    }

    #[test]
    fn aggregate_scalar_interpolation_returns_list() {
        let e = Evolution::from_scalars(vec![(0.0, 10.0), (1.0, 20.0)], OutOfRange::Error).unwrap();
        assert_eq!(e.interpolate_scalars(&at(0.5), None).unwrap(), vec![15.0]);
    }

    #[test]
    fn aggregate_rejects_mixed_kinds() {
        let scalar = Handle::new(scalar_curve(&[(0.0, 1.0)], OutOfRange::Error));
        let node = Handle::new(
            SubEvolution::from_node_fields(
                vec![(0.0, Handle::new(node_field(&poi1(1), &[1.0])))],
                OutOfRange::Error,
            )
            .unwrap(),
        );
        let mut e = Evolution::default();
        e.add_sub(scalar).unwrap();
        assert!(e.add_sub(node).is_err());
    }

    #[test]
    fn union_collects_sub_evolutions() {
        let e0 = Evolution::from_scalars(vec![(0.0, 1.0), (1.0, 2.0)], OutOfRange::Error).unwrap();
        let e1 = Evolution::from_scalars(vec![(0.0, 3.0), (1.0, 4.0)], OutOfRange::Error).unwrap();
        let u = e0.union(&e1).unwrap();
        assert_eq!(u.len(), 2);
        assert_eq!(
            u.interpolate_scalars(&at(0.5), None).unwrap(),
            vec![1.5, 3.5]
        );
    }

    #[test]
    fn scalar_series_set_labels_zones() {
        let e0 = Evolution::from_scalars(vec![(0.0, 1.0), (1.0, 2.0)], OutOfRange::Error).unwrap();
        let series = e0.scalar_series_set().unwrap();
        assert_eq!(series.len(), 1);
        assert_eq!(series[0].0, "value");
        assert_eq!(series[0].1, vec![(0.0, 1.0), (1.0, 2.0)]);
        // Two zones → labelled "zone 0" / "zone 1".
        let e1 = Evolution::from_scalars(vec![(0.0, 3.0), (1.0, 4.0)], OutOfRange::Error).unwrap();
        let u = e0.union(&e1).unwrap();
        let s = u.scalar_series_set().unwrap();
        assert_eq!(s.len(), 2);
        assert_eq!(s[0].0, "zone 0");
        assert_eq!(s[1].0, "zone 1");
    }

    #[test]
    fn shared_abscissas_validates_grid() {
        let sm = poi1(2);
        let f0 = NodeField::from_sub(node_field(&sm, &[0.0, 0.0]));
        let f1 = NodeField::from_sub(node_field(&sm, &[10.0, 20.0]));
        let e = Evolution::from_node_fields(&[(0.0, &f0), (2.0, &f1)], OutOfRange::Error).unwrap();
        assert_eq!(e.shared_abscissas().unwrap(), vec![0.0, 2.0]);
        assert_eq!(e.frame_count().unwrap(), 2);
        // frame 1 = the second tabulated NodeField.
        let frame = e.node_frame(1).unwrap();
        let sub = frame.get(0).unwrap().read();
        assert_eq!(sub.get(0, 0).unwrap(), 10.0);
        assert_eq!(sub.get(1, 0).unwrap(), 20.0);
    }

    #[test]
    fn from_node_fields_transposes_per_zone() {
        let sm = poi1(2);
        let f0 = NodeField::from_sub(node_field(&sm, &[0.0, 0.0]));
        let f1 = NodeField::from_sub(node_field(&sm, &[10.0, 20.0]));
        let e = Evolution::from_node_fields(&[(0.0, &f0), (1.0, &f1)], OutOfRange::Error).unwrap();
        assert_eq!(e.len(), 1);
        let field = e
            .interpolate_node_field(Input::Uniform(&at(0.5)), None)
            .unwrap();
        let sub = field.get(0).unwrap().read();
        assert_eq!(sub.get(0, 0).unwrap(), 5.0);
        assert_eq!(sub.get(1, 0).unwrap(), 10.0);
    }

    #[test]
    fn each_zone_makes_a_curve_where_it_appears() {
        // A from t = 0 to 1, B from t = 1 to 2: a curve each, on its own steps.
        let coords = Handle::new(Coords::new(1).unwrap());
        let support = |x: f64| {
            let nd = Node::create_in(coords.clone(), &[x]).unwrap();
            let mut sm = SubMesh::new(coords.clone(), ElementType::POI1);
            sm.add_cell(&[nd.id()]).unwrap();
            Handle::new(sm)
        };
        let (a, b) = (support(0.0), support(1.0));
        let field = |zones: &[(&Handle<SubMesh>, f64)]| {
            let mut f = NodeField::default();
            for &(sm, v) in zones {
                f.add_sub(Handle::new(node_field(sm, &[v]))).unwrap();
            }
            f
        };
        let steps = [
            (0.0, field(&[(&a, 0.0)])),
            (1.0, field(&[(&a, 10.0), (&b, 5.0)])),
            (2.0, field(&[(&b, 7.0)])),
        ];
        let steps: Vec<(f64, &NodeField)> = steps.iter().map(|(t, f)| (*t, f)).collect();
        let held = Evolution::from_node_fields(&steps, OutOfRange::Clamp).unwrap();
        assert_eq!(held.len(), 2);
        assert_eq!(held.get(0).unwrap().read().abscissas(), [0.0, 1.0]);
        assert_eq!(held.get(1).unwrap().read().abscissas(), [1.0, 2.0]);
        let values = |t: f64| -> Vec<f64> {
            let f = held
                .interpolate_node_field(Input::Uniform(&at(t)), None)
                .unwrap();
            f.iter().map(|z| z.read().get(0, 0).unwrap()).collect()
        };
        assert_eq!(values(0.5), [5.0, 5.0]);
        assert_eq!(values(1.5), [10.0, 6.0]);
        // Out of its steps, a curve applies its policy: B starts at t = 1.
        let strict = Evolution::from_node_fields(&steps, OutOfRange::Error).unwrap();
        let err = strict
            .interpolate_node_field(Input::Uniform(&at(0.5)), None)
            .unwrap_err();
        assert!(
            err.to_string()
                .contains("outside the tabulated range [1, 2]"),
            "{err}"
        );
    }

    #[test]
    fn two_zones_on_one_support_make_two_curves() {
        // E and ν in two zones of one subspace, at every step: a curve each.
        let fes = subspaces(1);
        let step = |e: f64, nu: f64| {
            let mut f = ElementField::default();
            for (name, v) in [("E", e), ("nu", nu)] {
                let z = ElementField::new(&fes, vec![name.into()])
                    .unwrap()
                    .get(0)
                    .unwrap();
                z.write().set_uniform(name, v).unwrap();
                f.add_sub(z).unwrap();
            }
            f
        };
        let (f0, f1) = (step(1.0, 0.3), step(2.0, 0.4));
        let e =
            Evolution::from_element_fields(&[(0.0, &f0), (1.0, &f1)], OutOfRange::Error).unwrap();
        assert_eq!(e.len(), 2);
        let at_1 = e
            .interpolate_element_field(Input::Uniform(&at(1.0)), None)
            .unwrap();
        let value = |name: &str| {
            at_1.iter()
                .find_map(|z| z.read().value(0, 0, name).ok())
                .unwrap()
        };
        assert_eq!((value("E"), value("nu")), (2.0, 0.4));
    }

    // ─── Names & field-through-curve interpolation ───────────────────────────

    /// A scalar curve `T → E` (double the abscissa), named on both axes.
    fn typed_curve() -> SubEvolution {
        scalar_curve(&[(0.0, 0.0), (10.0, 20.0)], OutOfRange::Error)
            .with_abscissa_types(vec!["T".into()])
            .unwrap()
            .with_ordinate_type("E".into())
            .unwrap()
    }

    #[test]
    fn ordinate_type_rejected_on_field_curve() {
        // A node-valued curve has no ordinate: its components name its values.
        let mut se = SubEvolution::from_node_fields(
            vec![(0.0, Handle::new(node_field(&poi1(1), &[1.0])))],
            OutOfRange::Error,
        )
        .unwrap();
        assert_eq!(se.ordinate_type(), None);
        assert!(se.set_ordinate_type("E".into()).is_err());
    }

    #[test]
    fn interpolate_field_maps_component_pointwise() {
        let se = typed_curve();
        // Input field carries the component "T" the curve reads.
        let input = node_field(&poi1(3), &[0.0, 5.0, 10.0]);
        let out = se
            .interpolate_node_field(Input::Field(&input), None)
            .unwrap();
        // Output is single-component, named after the ordinate.
        assert_eq!(out.components(), &["E".to_string()]);
        assert_eq!(out.get(0, 0).unwrap(), 0.0); // 2·0
        assert_eq!(out.get(1, 0).unwrap(), 10.0); // 2·5
        assert_eq!(out.get(2, 0).unwrap(), 20.0); // 2·10
    }

    #[test]
    fn interpolate_field_checks_type_correspondence() {
        // The curve reads "P"; the field carries "T" only.
        let se = scalar_curve(&[(0.0, 0.0), (1.0, 1.0)], OutOfRange::Error)
            .with_abscissa_types(vec!["P".into()])
            .unwrap();
        let input = node_field(&poi1(1), &[0.5]);
        let err = se
            .interpolate_node_field(Input::Field(&input), None)
            .unwrap_err();
        assert!(
            err.to_string().contains("reads 'P'; the input gives 'T'"),
            "{err}"
        );
    }

    #[test]
    fn an_unnamed_curve_reads_its_default_name() {
        // Not named: the curve reads `absc1`, which a field of `T` lacks…
        let se = scalar_curve(&[(0.0, 0.0), (1.0, 1.0)], OutOfRange::Error);
        let input = node_field(&poi1(1), &[0.5]);
        assert!(se
            .interpolate_node_field(Input::Field(&input), None)
            .is_err());
        // …and that a field naming it gives.
        let named = input.rename_component("T", "absc1").unwrap();
        let out = se
            .interpolate_node_field(Input::Field(&named), None)
            .unwrap();
        assert_eq!(out.get(0, 0).unwrap(), 0.5);
    }

    #[test]
    fn interpolate_field_out_of_range_honours_policy() {
        let se = typed_curve(); // range [0, 10], Error
        let input = node_field(&poi1(1), &[15.0]); // beyond the range
        assert!(se
            .interpolate_node_field(Input::Field(&input), None)
            .is_err());
        // Clamp → the endpoint value (20).
        let out = se
            .interpolate_node_field(Input::Field(&input), Some(OutOfRange::Clamp))
            .unwrap();
        assert_eq!(out.get(0, 0).unwrap(), 20.0);
    }

    #[test]
    fn aggregate_interpolate_node_field_end_to_end() {
        // A single-curve named scalar Evolution used as a transfer function.
        let mut e =
            Evolution::from_scalars(vec![(0.0, 0.0), (10.0, 20.0)], OutOfRange::Error).unwrap();
        e.set_abscissa_types(vec!["T".into()]).unwrap();
        e.set_ordinate_type("E".into()).unwrap();
        let input = NodeField::from_sub(node_field(&poi1(2), &[0.0, 10.0]));
        let out = e
            .interpolate_node_field(Input::Field(&input), None)
            .unwrap();
        let sub = out.get(0).unwrap().read();
        assert_eq!(sub.components(), &["E".to_string()]);
        assert_eq!(sub.get(0, 0).unwrap(), 0.0);
        assert_eq!(sub.get(1, 0).unwrap(), 20.0);
    }

    /// Several curves map a field into several components, each curve reading
    /// its own variables — one of them, here, a table of two.
    #[test]
    fn curves_of_different_variables_map_one_field() {
        let e = scalar_curve(&[(0.0, 1.0), (10.0, 3.0)], OutOfRange::Error)
            .with_abscissa_types(vec!["T".into()])
            .unwrap()
            .with_ordinate_type("E".into())
            .unwrap();
        let table = SubEvolution::from_scalars(
            vec![
                ([0.0, 0.0], 0.0),
                ([0.0, 1.0], 1.0),
                ([10.0, 0.0], 10.0),
                ([10.0, 1.0], 11.0),
            ],
            OutOfRange::Error,
        )
        .unwrap()
        .with_abscissa_types(vec!["T".into(), "phi".into()])
        .unwrap()
        .with_ordinate_type("s".into())
        .unwrap();
        let mut laws = Evolution::default();
        laws.add_sub(Handle::new(e)).unwrap();
        laws.add_sub(Handle::new(table)).unwrap();
        let sm = poi1(2);
        let mut input = SubNodeField::from_poi1(&sm, vec!["phi".into(), "T".into()]).unwrap();
        input.set(0, 0, 0.5).unwrap();
        input.set(0, 1, 5.0).unwrap();
        input.set(1, 0, 1.0).unwrap();
        input.set(1, 1, 10.0).unwrap();
        let out = laws
            .interpolate_node_field(Input::Field(&NodeField::from_sub(input)), None)
            .unwrap();
        let z = out.get(0).unwrap().read();
        assert_eq!(z.components(), &["E".to_string(), "s".to_string()]);
        assert!((z.get(0, 0).unwrap() - 2.0).abs() < 1e-12); // E(5)
        assert!((z.get(0, 1).unwrap() - 5.5).abs() < 1e-12); // T + φ
        assert!((z.get(1, 1).unwrap() - 11.0).abs() < 1e-12);
    }

    /// `f(x, y) = 1 + 2x + 3y + 4xy` is linear in each variable alone: a full
    /// grid reproduces it exactly.
    #[test]
    fn a_grid_reproduces_a_bilinear_function() {
        let f = |x: f64, y: f64| 1.0 + 2.0 * x + 3.0 * y + 4.0 * x * y;
        let samples: Vec<([f64; 2], f64)> = [0.0, 1.0, 3.0]
            .iter()
            .flat_map(|&x| [0.0, 2.0].map(move |y| ([x, y], f(x, y))))
            .collect();
        let t = SubEvolution::from_scalars(samples, OutOfRange::Error).unwrap();
        for (x, y) in [(0.3, 0.4), (1.0, 1.9), (2.2, 0.05), (3.0, 2.0), (0.0, 0.0)] {
            let got = t
                .interpolate_scalar(&[("absc1", x), ("absc2", y)], None)
                .unwrap();
            assert!((got - f(x, y)).abs() < 1e-12, "f({x}, {y}): {got}");
        }
    }

    /// Scattered samples of three variables, in units far apart.
    fn scattered() -> Vec<[f64; 3]> {
        let mut samples = Vec::new();
        for i in 0..40 {
            let i = f64::from(i);
            samples.push([
                20.0 + 480.0 * (i * 0.618_034).fract(),
                (i * 0.754_878).fract(),
                1e-3 * (i * 0.569_84).fract(),
            ]);
        }
        samples
    }

    /// A function linear in all its variables is reproduced exactly from
    /// scattered samples, which the first variable alone would not separate.
    #[test]
    fn scattered_samples_reproduce_a_linear_function() {
        let f = |x: &[f64; 3]| 1.0 + 0.2 * x[0] - 30.0 * x[1] + 4e4 * x[2];
        let samples = scattered();
        let t = SubEvolution::from_scalars(
            samples.iter().map(|x| (*x, f(x))).collect(),
            OutOfRange::Error,
        )
        .unwrap();
        // Between any two samples, a point is inside the domain.
        for (a, b) in samples.iter().zip(samples.iter().skip(1)) {
            let x: [f64; 3] = std::array::from_fn(|k| 0.3 * a[k] + 0.7 * b[k]);
            let at = [("absc1", x[0]), ("absc2", x[1]), ("absc3", x[2])];
            let got = t.interpolate_scalar(&at, None).unwrap();
            assert!((got - f(&x)).abs() < 1e-9, "{x:?}: {got}");
        }
    }

    /// Neither the order of the samples nor that of the variables changes a
    /// value, to the last bit — on a cloud, and on a grid missing its centre,
    /// where the four samples around the hole leave a choice of triangles.
    #[test]
    fn the_order_of_samples_and_variables_does_not_matter() {
        let cloud: Vec<[f64; 2]> = scattered().iter().map(|x| [x[0], x[1]]).collect();
        let holed: Vec<[f64; 2]> = (0..25)
            .filter(|i| *i != 12)
            .map(|i| [f64::from(i / 5), f64::from(i % 5)])
            .collect();
        for samples in [cloud, holed] {
            let v = |x: &[f64; 2]| (x[0] + 3.0 * x[1]).sin();
            let table = |xs: Vec<([f64; 2], f64)>, names: [&str; 2]| {
                SubEvolution::from_scalars(xs, OutOfRange::Clamp)
                    .unwrap()
                    .with_abscissa_types(names.map(String::from).to_vec())
                    .unwrap()
            };
            let given = table(samples.iter().map(|x| (*x, v(x))).collect(), ["x", "y"]);
            let swapped = table(
                samples.iter().rev().map(|x| ([x[1], x[0]], v(x))).collect(),
                ["y", "x"],
            );
            let last = samples[samples.len() - 1];
            for i in 0..100 {
                let i = f64::from(i);
                let at = [
                    ("x", 1.1 * last[0] * (i * 0.618_034).fract()),
                    ("y", 1.1 * last[1] * (i * 0.754_878).fract()),
                ];
                assert_eq!(
                    given.interpolate_scalar(&at, None).unwrap(),
                    swapped.interpolate_scalar(&at, None).unwrap(),
                    "{at:?}"
                );
            }
        }
    }

    /// The unit of a variable changes no value, even where only the order of the
    /// variables settles which samples are joined: around the missing centre.
    #[test]
    fn the_unit_of_a_variable_does_not_matter() {
        let centre = |unit: f64| {
            let samples = (0..9).filter(|i| *i != 4).map(|i| {
                let (x, y) = (f64::from(i / 3), f64::from(i % 3));
                ([x, unit * y], if x == 1.0 { 1.0 } else { 0.0 })
            });
            SubEvolution::from_scalars(samples.collect(), OutOfRange::Error)
                .unwrap()
                .interpolate_scalar(&[("absc1", 1.0), ("absc2", unit)], None)
                .unwrap()
        };
        for unit in [1e-3, 0.3, 7.0, 1e6] {
            assert_eq!(centre(unit), centre(1.0), "{unit}");
        }
    }

    /// A variable given by decades has samples too close to be joined: refused,
    /// and read back exactly once tabulated by its logarithm.
    #[test]
    fn decades_are_tabulated_by_their_logarithm() {
        let table = |rate: fn(f64) -> f64| {
            let samples = (0..31).map(|i| {
                let (t, decade) = (f64::from(i / 8) * 200.0, f64::from(i % 8) - 4.0);
                ([t, rate(decade)], t + decade.powi(3))
            });
            SubEvolution::from_scalars(samples.collect(), OutOfRange::Error).unwrap()
        };
        let at = [("absc1", 300.0), ("absc2", 0.5)];
        let rates = table(|d| 10f64.powf(d));
        let message = rates.interpolate_scalar(&at, None).unwrap_err().to_string();
        assert!(message.contains("too close"), "{message}");
        let t = table(|d| d);
        for x in t.abscissas().chunks(2) {
            let at = [("absc1", x[0]), ("absc2", x[1])];
            let v = t.interpolate_scalar(&at, None).unwrap();
            assert!((v - (x[0] + x[1].powi(3))).abs() < 1e-9, "{x:?}: {v}");
        }
    }

    /// Samples a millionth away from a plane: `a` and `b` take the same values, so
    /// that their names settle whether rounding tells the table from a flat one.
    #[test]
    fn a_table_that_its_names_make_flat_is_refused() {
        let read = |names: [&str; 3]| {
            let samples = vec![
                ([0.0, 0.0, 0.0], 0.0),
                ([1.0, 1.0, 1.0], 1.0),
                ([0.0, 1.0, 0.5000005], 2.0),
                ([1.0, 0.0, 0.5000005], 3.0),
                ([0.0, 0.5, 0.25], 4.0),
                ([0.5, 0.0, 0.25000125], 5.0),
            ];
            SubEvolution::from_scalars(samples, OutOfRange::Error)
                .unwrap()
                .with_abscissa_types(names.map(String::from).to_vec())
                .unwrap()
                .interpolate_scalar(&[("a", 0.5), ("b", 0.5), ("c", 0.5)], None)
        };
        // Halfway between the first two samples.
        assert!((read(["a", "b", "c"]).unwrap() - 0.5).abs() < 1e-9);
        let message = read(["b", "a", "c"]).unwrap_err().to_string();
        assert!(message.contains("too close"), "{message}");
    }

    /// Off a grid the domain is the triangle (0, 0), (2, 0), (0, 1): the policy
    /// applies beyond its slanted side, where each variable is in its range.
    #[test]
    fn a_scattered_table_honours_its_domain() {
        let samples = vec![([0.0, 0.0], 1.0), ([2.0, 0.0], 3.0), ([0.0, 1.0], 7.0)];
        let t = SubEvolution::from_scalars(samples.clone(), OutOfRange::Error).unwrap();
        let v = |x: f64, y: f64, p: Option<OutOfRange>| {
            t.interpolate_scalar(&[("absc1", x), ("absc2", y)], p)
        };
        assert!((v(0.5, 0.5, None).unwrap() - (1.0 + 0.5 + 3.0)).abs() < 1e-12);
        let message = v(1.5, 0.75, None).unwrap_err().to_string();
        assert!(message.contains("absc1 = 1.5, absc2 = 0.75"), "{message}");
        // Over their ranges, (0.75, 0.75) is nearest to the middle of the side…
        let clamp = Some(OutOfRange::Clamp);
        assert!((v(1.5, 0.75, clamp).unwrap() - 5.0).abs() < 1e-12);
        // … beyond the end of that side, to the corner…
        assert_eq!(v(10_000.0, 5_002.0, clamp).unwrap(), 7.0);
        // … and a point past a corner to that corner, however far.
        for x in [9.0, 1e20, f64::INFINITY] {
            assert!((v(x, -1.0, clamp).unwrap() - 3.0).abs() < 1e-9, "{x}");
        }
        let message = v(f64::NAN, 0.5, clamp).unwrap_err().to_string();
        assert!(message.contains("absc1 = NaN"), "{message}");
        // Not extrapolated, whether the call or the table asks for it.
        let extrapolate = OutOfRange::Extrapolate;
        assert!(v(0.5, 0.25, Some(extrapolate)).is_err());
        assert!(SubEvolution::from_scalars(samples, extrapolate).is_err());
        // A variable the input lacks is refused.
        assert!(t.interpolate_scalar(&at(0.5), None).is_err());
    }

    /// A variable tabulated at a single value has it as its only range, whether it
    /// comes first or last.
    #[test]
    fn a_single_value_is_a_range_of_one_point() {
        for one in [0, 1] {
            let abscissa = |v: f64| if one == 0 { [5.0, v] } else { [v, 5.0] };
            let t = SubEvolution::from_scalars(
                vec![(abscissa(0.0), 1.0), (abscissa(1.0), 2.0)],
                OutOfRange::Error,
            )
            .unwrap();
            let v = |x: f64, p: Option<OutOfRange>| {
                let names = ["absc1", "absc2"];
                t.interpolate_scalar(&[(names[one], x), (names[1 - one], 0.5)], p)
            };
            assert_eq!(v(5.0, None).unwrap(), 1.5);
            assert!(v(6.0, None).is_err());
            assert_eq!(v(6.0, Some(OutOfRange::Clamp)).unwrap(), 1.5);
        }
    }

    /// The flag that tells a grid is saved with the table: read back, a
    /// scattered table is still read as one.
    #[test]
    fn a_scattered_table_survives_an_archive() {
        use crate::archive::Portable;
        let samples: Vec<([f64; 3], f64)> = scattered().iter().map(|x| (*x, x[1])).collect();
        let t = SubEvolution::from_scalars(samples, OutOfRange::Error).unwrap();
        let back = SubEvolution::from_bytes(&t.to_bytes().unwrap()).unwrap();
        let at = [("absc1", 250.0), ("absc2", 0.5), ("absc3", 5e-4)];
        let value = back.interpolate_scalar(&at, None).unwrap();
        assert!((value - 0.5).abs() < 1e-12);
    }

    /// Tuples of mixed lengths, and repeated tuples, are refused at build time.
    #[test]
    fn a_table_validates_its_abscissas() {
        assert!(SubEvolution::from_scalars(
            vec![(vec![0.0, 0.0], 1.0), (vec![1.0], 2.0)],
            OutOfRange::Error,
        )
        .is_err());
        assert!(SubEvolution::from_scalars(
            vec![([0.0, 1.0], 1.0), ([0.0, 1.0], 2.0)],
            OutOfRange::Error,
        )
        .is_err());
        // A range must be finite off a grid, not only its ends.
        for end in [1.5e308, f64::INFINITY] {
            let message = SubEvolution::from_scalars(
                vec![([0.0, -end], 1.0), ([0.0, end], 2.0), ([1.0, 0.0], 3.0)],
                OutOfRange::Error,
            )
            .unwrap_err()
            .to_string();
            assert!(message.contains("variable 2 spans"), "{message}");
        }
        // Two samples off a grid are aligned: they do not define a plane.
        let message = SubEvolution::from_scalars(
            vec![([0.0, 0.0], 1.0), ([1.0, 1.0], 2.0)],
            OutOfRange::Error,
        )
        .unwrap_err()
        .to_string();
        assert!(message.contains("aligned"), "{message}");
    }

    #[test]
    fn types_round_trip_on_aggregate() {
        let mut e =
            Evolution::from_scalars(vec![(0.0, 0.0), (1.0, 1.0)], OutOfRange::Error).unwrap();
        e.set_abscissa_types(vec!["time".into()]).unwrap();
        e.set_ordinate_type("force".into()).unwrap();
        assert_eq!(e.abscissa_types(), ["time"]);
        assert_eq!(e.ordinate_type().as_deref(), Some("force"));
    }

    // ─── Laws on their supports ──────────────────────────────────────────────

    #[test]
    fn each_law_applies_on_its_support() {
        // S_a steel, S_c copper, S_t a third zone no law applies on.
        let fes = subspaces(3);
        let (sa, sc, st) = (
            fes.get(0).unwrap(),
            fes.get(1).unwrap(),
            fes.get(2).unwrap(),
        );
        let out = two_materials(&fes)
            .interpolate_element_field(Input::Field(&temperature(&fes, 170.0)), None)
            .unwrap();
        assert_eq!(out.len(), 2);
        assert!(close(e_nu_on(&out, &sa), (200e3, 0.305)));
        assert!(close(e_nu_on(&out, &sc), (110e3, 0.35)));
        assert!(!out.iter().any(|z| z.read().support().same_object(&st)));
    }

    #[test]
    fn a_uniform_input_places_supported_laws_as_constant_zones() {
        let fes = subspaces(2);
        let laws = two_materials(&fes);
        let out = laws
            .interpolate_element_field(Input::Uniform(&[("T", 170.0)]), None)
            .unwrap();
        assert_eq!(out.len(), 2);
        assert!(close(e_nu_on(&out, &fes.get(0).unwrap()), (200e3, 0.305)));
        assert!(close(e_nu_on(&out, &fes.get(1).unwrap()), (110e3, 0.35)));
        // The scalar output ignores the supports: one number per curve.
        let v = laws.interpolate_scalars(&[("T", 170.0)], None).unwrap();
        let want = [200e3, 0.305, 110e3, 0.35];
        assert!(v
            .iter()
            .zip(want)
            .all(|(a, b)| (a - b).abs() < 1e-6 * b.max(1.0)));
    }

    #[test]
    fn two_laws_of_one_component_on_one_support_are_refused() {
        let fes = subspaces(2);
        let mut laws = two_materials(&fes);
        laws.add_sub(law("E", (1.0, 2.0), Some(fes.get(0).unwrap())))
            .unwrap();
        let field = temperature(&fes, 170.0);
        for input in [Input::Uniform(&[("T", 170.0)]), Input::Field(&field)] {
            let err = laws.interpolate_element_field(input, None).unwrap_err();
            assert!(
                err.to_string()
                    .contains("two curves give the component 'E'"),
                "{err}"
            );
        }
    }

    #[test]
    fn a_law_without_support_is_placed_by_its_input() {
        let fes = subspaces(2);
        let mut laws = Evolution::default();
        laws.add_sub(law("E", (210e3, 190e3), None)).unwrap();
        // At a field: on every input zone.
        let out = laws
            .interpolate_element_field(Input::Field(&temperature(&fes, 20.0)), None)
            .unwrap();
        assert_eq!(out.len(), 2);
        assert!(out
            .iter()
            .all(|z| z.read().value(0, 0, "E").unwrap() == 210e3));
        // At uniform values: nothing places it.
        let err = laws
            .interpolate_element_field(Input::Uniform(&[("T", 20.0)]), None)
            .unwrap_err();
        assert!(err.to_string().contains("has no support"), "{err}");
    }

    #[test]
    fn a_support_names_gauss_points_only() {
        let fes = subspaces(1);
        // A table of fields has no support to set.
        let mut fields = SubEvolution::from_node_fields(
            vec![(0.0, Handle::new(node_field(&poi1(1), &[1.0])))],
            OutOfRange::Error,
        )
        .unwrap();
        assert!(fields.set_support(Some(fes.get(0).unwrap())).is_err());
        // A law with a support gives no node field.
        let mut laws = Evolution::default();
        laws.add_sub(law("T", (0.0, 1.0), Some(fes.get(0).unwrap())))
            .unwrap();
        let input = NodeField::from_sub(node_field(&poi1(1), &[20.0]));
        let err = laws
            .interpolate_node_field(Input::Field(&input), None)
            .unwrap_err();
        assert!(err.to_string().contains("Gauss points"), "{err}");
    }

    #[test]
    fn a_law_whose_support_the_input_lacks_is_refused() {
        let fes = subspaces(2);
        let mut laws = Evolution::default();
        laws.add_sub(law("E", (1.0, 2.0), Some(fes.get(1).unwrap())))
            .unwrap();
        // The input lies on the first subspace only.
        let only_first = ElementField::from_sub(
            SubElementField::new(fes.get(0).unwrap(), vec!["T".into()]).unwrap(),
        );
        let err = laws
            .interpolate_element_field(Input::Field(&only_first), None)
            .unwrap_err();
        assert!(
            err.to_string().contains("on which the input has no zone"),
            "{err}"
        );
    }

    #[test]
    fn a_curve_reads_its_variables_by_name() {
        // k = 1000·T + t, tabulated on [0, 1000]², its variables in either order.
        let corners = [(0.0, 0.0), (0.0, 1000.0), (1000.0, 0.0), (1000.0, 1000.0)];
        let k1 = SubEvolution::from_scalars(
            corners
                .iter()
                .map(|&(a, b)| ([a, b], 1000.0 * a + b))
                .collect(),
            OutOfRange::Error,
        )
        .unwrap()
        .with_abscissa_types(vec!["T".into(), "t".into()])
        .unwrap()
        .with_ordinate_type("k1".into())
        .unwrap();
        let k2 = SubEvolution::from_scalars(
            corners
                .iter()
                .map(|&(a, b)| ([a, b], 1000.0 * b + a))
                .collect(),
            OutOfRange::Error,
        )
        .unwrap()
        .with_abscissa_types(vec!["t".into(), "T".into()])
        .unwrap()
        .with_ordinate_type("k2".into())
        .unwrap();
        let mut laws = Evolution::default();
        laws.add_sub(Handle::new(k1)).unwrap();
        laws.add_sub(Handle::new(k2)).unwrap();
        for x in [[("T", 170.0), ("t", 2.0)], [("t", 2.0), ("T", 170.0)]] {
            let v = laws.interpolate_scalars(&x, None).unwrap();
            assert!(v.iter().all(|k| (k - 170_002.0).abs() < 1e-6), "{v:?}");
        }
        // At a field, by the components' names, whatever their order.
        let mut input = SubNodeField::from_poi1(&poi1(1), vec!["t".into(), "T".into()]).unwrap();
        input.set(0, 0, 2.0).unwrap();
        input.set(0, 1, 170.0).unwrap();
        let out = laws
            .interpolate_node_field(Input::Field(&NodeField::from_sub(input)), None)
            .unwrap();
        let z = out.get(0).unwrap().read();
        assert!((z.get(0, 0).unwrap() - 170_002.0).abs() < 1e-6);
        assert!((z.get(0, 1).unwrap() - 170_002.0).abs() < 1e-6);
        // A variable the input lacks, and a name given twice, are refused.
        let err = laws.interpolate_scalars(&[("T", 170.0)], None).unwrap_err();
        assert!(
            err.to_string().contains("reads 't'; the input gives 'T'"),
            "{err}"
        );
        assert!(laws
            .interpolate_scalars(&[("T", 1.0), ("t", 2.0), ("T", 3.0)], None)
            .is_err());
    }

    #[test]
    fn a_table_is_always_named() {
        let t =
            SubEvolution::from_scalars(vec![([0.0, 0.0, 0.0], 1.0)], OutOfRange::Error).unwrap();
        assert_eq!(t.abscissa_types(), ["absc1", "absc2", "absc3"]);
        assert_eq!(t.ordinate_type(), Some(DEFAULT_ORDINATE));
        let mut c = scalar_curve(&[(0.0, 1.0)], OutOfRange::Error);
        assert!(c.set_abscissa_types(Vec::new()).is_err());
        assert!(c.set_abscissa_types(vec!["a".into(), "b".into()]).is_err());
        let fields = SubEvolution::from_node_fields(
            vec![(0.0, Handle::new(node_field(&poi1(1), &[1.0])))],
            OutOfRange::Error,
        )
        .unwrap();
        assert_eq!(
            (fields.abscissa_types(), fields.ordinate_type()),
            (&["absc1".to_string()][..], None)
        );
    }

    #[test]
    fn renaming_a_variable_leaves_the_original() {
        let c = scalar_curve(&[(0.0, 1.0)], OutOfRange::Error)
            .with_abscissa_types(vec!["T".into()])
            .unwrap();
        let mut e = Evolution::default();
        e.add_sub(Handle::new(c)).unwrap();
        e.add_sub(Handle::new(scalar_curve(&[(0.0, 2.0)], OutOfRange::Error)))
            .unwrap();
        let r = e.rename_abscissa("T", "theta").unwrap();
        assert_eq!(r.get(0).unwrap().read().abscissa_types(), ["theta"]);
        assert_eq!(e.get(0).unwrap().read().abscissa_types(), ["T"]);
        // The curve that does not read `T` is shared as it is.
        assert!(r.get(1).unwrap().same_object(&e.get(1).unwrap()));
        // No curve reads it, or the curve already reads the new name: refused.
        assert!(e.rename_abscissa("phi", "x").is_err());
        let two = SubEvolution::from_scalars(vec![([0.0, 0.0], 1.0)], OutOfRange::Error)
            .unwrap()
            .with_abscissa_types(vec!["T".into(), "t".into()])
            .unwrap();
        assert!(two.rename_abscissa("T", "t").is_err());
    }

    #[test]
    fn field_values_are_shared_not_copied() {
        let sm = poi1(2);
        let f0 = NodeField::from_sub(node_field(&sm, &[0.0, 0.0]));
        let f1 = NodeField::from_sub(node_field(&sm, &[10.0, 20.0]));
        let e = Evolution::from_node_fields(&[(0.0, &f0), (1.0, &f1)], OutOfRange::Error).unwrap();
        let source = f1.get(0).unwrap();
        let Values::Node(fields) = e.get(0).unwrap().read().values().clone() else {
            panic!("node values");
        };
        assert!(fields[1].same_object(&source));
        assert!(e
            .node_frame(1)
            .unwrap()
            .get(0)
            .unwrap()
            .same_object(&source));
    }

    #[test]
    fn one_field_tabulated_twice_blends() {
        let f = Handle::new(node_field(&poi1(2), &[3.0, 4.0]));
        let e = SubEvolution::from_node_fields(vec![(0.0, f.clone()), (1.0, f)], OutOfRange::Error)
            .unwrap();
        let mid = e
            .interpolate_node_field(Input::Uniform(&at(0.5)), None)
            .unwrap();
        assert_eq!((mid.get(0, 0).unwrap(), mid.get(1, 0).unwrap()), (3.0, 4.0));
    }
}
