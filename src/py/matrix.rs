//! Python wrappers for [`crate::containers::matrix::SubMatrix`] and the
//! aggregate [`crate::containers::matrix::Matrix`].

use crate::aggregate::Aggregate;
use crate::atoms::NodeId;
use crate::containers::matrix::{DofOrdering, Matrix, SubMatrix, Symmetry};
use crate::handle::Handle;
use crate::models::Physics;
use crate::py::borrowed_names;
use crate::py::mesh::submesh_handle;
use crate::py::node::PyNode;
use crate::py::node_field::PyNodeField;
use pyo3::prelude::*;

/// Flattened COO entries as exposed to Python: one
/// `(row_node, row_field, col_node, col_field, value)` tuple per entry.
type PyMatrixEntries = Vec<(u32, String, u32, String, f64)>;

/// Reject a divisor that would make every value of the result non-finite.
///
/// The Rust operator stops the program on one — a scalar operator yields the
/// value type, so it has no fallible form to return. Here a zero can actually
/// reach us from user data, so it becomes the exception Python expects.
fn check_divisor(rhs: f64, what: &str) -> PyResult<()> {
    if rhs == 0.0 {
        return Err(pyo3::exceptions::PyZeroDivisionError::new_err(format!(
            "{what} division by zero"
        )));
    }
    if !rhs.is_finite() {
        return Err(pyo3::exceptions::PyValueError::new_err(format!(
            "{what} division by {rhs}: every value of the result would be non-finite"
        )));
    }
    Ok(())
}

// ─── PySubMatrix ───────────────────────────────────────────────────────────

/// One block (a COO sub-matrix) of a global `Matrix`, viewed by indexing
/// (`matrix[i]`) — never constructed directly. Build a block at the parent
/// level with `Matrix.block(...)` (a unit `Matrix`), composed with `|`.
#[cfg_attr(feature = "stub-gen", pyo3_stub_gen::derive::gen_stub_pyclass)]
#[pyclass(name = "SubMatrix")]
pub struct PySubMatrix {
    pub(crate) handle: Handle<SubMatrix>,
}

impl PySubMatrix {
    /// The ids of a `(row, column)` node pair, each checked against the
    /// `Coords` of its support.
    fn dof_nodes(&self, row: &PyNode, col: &PyNode) -> PyResult<(NodeId, NodeId)> {
        let block = self.handle.read();
        let rows = block.row_support().read().coords();
        let cols = block.col_support().read().coords();
        Ok((row.id_in(Some(&rows))?, col.id_in(Some(&cols))?))
    }
}

#[cfg_attr(feature = "stub-gen", pyo3_stub_gen::derive::gen_stub_pymethods)]
#[pymethods]
impl PySubMatrix {
    /// Accumulate `value` at row `(row_node, row_field)`, column
    /// `(col_node, col_field)` (COO entry).
    fn add_entry(
        &self,
        row_node: PyRef<'_, PyNode>,
        row_field: &str,
        col_node: PyRef<'_, PyNode>,
        col_field: &str,
        value: f64,
    ) -> PyResult<()> {
        let (rn, cn) = self.dof_nodes(&row_node, &col_node)?;
        self.handle
            .write()
            .add_entry(rn, row_field, cn, col_field, value)?;
        Ok(())
    }

    /// Value at row `(row_node, row_field)`, column `(col_node, col_field)`.
    /// Raises on a computed block, which holds no value: read the assembled
    /// `Matrix` it belongs to.
    fn get(
        &self,
        row_node: PyRef<'_, PyNode>,
        row_field: &str,
        col_node: PyRef<'_, PyNode>,
        col_field: &str,
    ) -> PyResult<f64> {
        let (rn, cn) = self.dof_nodes(&row_node, &col_node)?;
        Ok(self.handle.read().get(rn, row_field, cn, col_field)?)
    }

    /// Number of rows of this block.
    #[getter]
    fn n_rows(&self) -> usize {
        self.handle.read().n_rows()
    }

    /// Number of columns of this block.
    #[getter]
    fn n_cols(&self) -> usize {
        self.handle.read().n_cols()
    }

    /// Number of stored COO entries.
    #[getter]
    fn entry_count(&self) -> usize {
        self.handle.read().entry_count()
    }

    /// Estimated heap bytes of this block: its stored entries, each an index,
    /// an index and a value. Supports and variable names, being shared, are not
    /// counted; a computed block stores nothing and answers `0`.
    #[getter]
    fn memory_bytes(&self) -> usize {
        self.handle.read().memory_bytes()
    }

    /// Whether this block is symmetric **on its own**. A block that carries only
    /// half of a symmetry — a constraint's `C` or `Cᵀ` — answers `False`: it is
    /// symmetric only paired, which `Matrix.symmetric` is what resolves.
    #[getter]
    fn is_symmetric(&self) -> bool {
        self.handle.read().is_symmetric()
    }

    /// The scalar factor applied to every value this block emits (`1.0` unless
    /// the parent `Matrix` was built via `matrix * scalar` / `matrix / scalar`).
    #[getter]
    fn factor(&self) -> f64 {
        self.handle.read().factor()
    }

    /// `sub_matrix * scalar` — a fresh block carrying the scaled `factor`
    /// (lazy: no stored value is rewritten, so it works on a *computed* block
    /// too, whose values only exist once the matrix is assembled).
    fn __mul__(&self, rhs: f64) -> PySubMatrix {
        PySubMatrix {
            handle: Handle::new(&*self.handle.read() * rhs),
        }
    }

    /// `scalar * sub_matrix` — the mirror of `sub_matrix * scalar`.
    fn __rmul__(&self, lhs: f64) -> PySubMatrix {
        self.__mul__(lhs)
    }

    /// `sub_matrix / scalar` — a fresh block carrying the divided `factor`
    /// (lazy). Raises `ZeroDivisionError` for a divisor of zero, and
    /// `ValueError` for one that is not finite: either would make every value
    /// the block emits non-finite.
    fn __truediv__(&self, rhs: f64) -> PyResult<PySubMatrix> {
        check_divisor(rhs, "sub_matrix")?;
        Ok(PySubMatrix {
            handle: Handle::new(&*self.handle.read() / rhs),
        })
    }

    /// The physics nature(s) of the sub-model that produced this block, as a list
    /// of tags (`"mechanical"`, `"thermal"`, `"diffusion"`, `"radiation"`,
    /// `"constraint"`, `"contact"`, `"acoustic"`, `"other"`). **Empty** for a block
    /// built outside assembly, or several tags for a coupled physics. Set by the
    /// assembler; used by `Matrix.filter`.
    fn physics(&self) -> Vec<String> {
        self.handle
            .read()
            .physics()
            .iter()
            .map(|p| p.name().to_string())
            .collect()
    }

    /// Variable (field) names this block addresses.
    fn field_names(&self) -> Vec<String> {
        self.handle.read().field_names()
    }

    /// `(node_id, field_name)` tuples for each row, in order.
    fn row_dofs(&self) -> Vec<(u32, String)> {
        self.handle
            .read()
            .row_dofs()
            .into_iter()
            .map(|(nid, name)| (nid.0, name))
            .collect()
    }

    /// `(node_id, field_name)` tuples for each column, in order.
    fn col_dofs(&self) -> Vec<(u32, String)> {
        self.handle
            .read()
            .col_dofs()
            .into_iter()
            .map(|(nid, name)| (nid.0, name))
            .collect()
    }

    /// List of `(row_node, row_field, col_node, col_field, value)`
    /// tuples, in insertion order. Raises on a computed block, which holds no
    /// value, as `get` does.
    fn entries(&self) -> PyResult<PyMatrixEntries> {
        Ok(self
            .handle
            .read()
            .iter_entries()?
            .into_iter()
            .map(|(rn, rf, cn, cf, v)| (rn.0, rf, cn.0, cf, v))
            .collect())
    }

    fn __len__(&self) -> usize {
        self.handle.read().entry_count()
    }
}

// ─── PyMatrix (aggregate) ──────────────────────────────────────────────────

/// A global finite-element matrix, assembled from rectangular blocks
/// (`SubMatrix`).
///
/// An assembler (`pyrucast.matrix.stiffness`, …) returns it assembled. Blocks
/// written with `Matrix.block(...)` and composed with `|` get their values from
/// `assemble()`. Index it (`matrix[i]`) to reach a block.
#[cfg_attr(feature = "stub-gen", pyo3_stub_gen::derive::gen_stub_pyclass)]
#[pyclass(name = "Matrix")]
pub struct PyMatrix {
    pub(crate) inner: Matrix,
}

#[cfg_attr(feature = "stub-gen", pyo3_stub_gen::derive::gen_stub_pymethods)]
#[pymethods]
impl PyMatrix {
    /// `Matrix()` — empty matrix. Build blocks with `Matrix.block(...)` and
    /// compose them with `|`.
    #[new]
    fn py_new() -> Self {
        Self {
            inner: Matrix::empty(),
        }
    }

    /// `Matrix.block(row_support, col_support, dual_vars, primal_vars, ordering="nodes_then_vars", symmetry="none")`
    /// — a single-block `Matrix` (unit aggregate). `row_support` /
    /// `col_support` may each be a `SubMesh` view or a **unitary** `Mesh`.
    /// `ordering` is `"nodes_then_vars"` (default) or `"vars_then_nodes"`.
    /// Fill entries via the block view (`block[0].add_entry(...)`) and
    /// compose several blocks with `|`, then `assemble()`.
    #[classmethod]
    #[pyo3(signature = (row_support, col_support, dual_vars, primal_vars, ordering=DofOrdering::NodesThenVars, symmetry=Symmetry::None))]
    fn block(
        _cls: &pyo3::Bound<'_, pyo3::types::PyType>,
        row_support: &Bound<'_, PyAny>,
        col_support: &Bound<'_, PyAny>,
        dual_vars: Vec<String>,
        primal_vars: Vec<String>,
        ordering: DofOrdering,
        symmetry: Symmetry,
    ) -> PyResult<Self> {
        let row = submesh_handle(row_support)?;
        let col = submesh_handle(col_support)?;
        let sub = SubMatrix::new(row, col, dual_vars, primal_vars, ordering, symmetry)?;
        let mut m = Matrix::empty();
        m.add_sub(Handle::new(sub))?;
        Ok(Self { inner: m })
    }

    /// Assemble this matrix **from its blocks alone** — no `Model` — on the
    /// configuration active now, in place: a computed block is computed, a
    /// written block brings its values. A matrix is assembled once: on one
    /// that already is, this does nothing.
    ///
    /// Needed for blocks put together without their values (`Matrix.block`,
    /// `|`, `filter`, `exclude`). Not needed after `matrix * scalar`
    /// nor after a sum: both carry the assembled values along —
    /// `pyrucast.solver.solve(m / dt + k, rhs)`.
    fn assemble(&mut self) -> PyResult<()> {
        self.inner.assemble()?;
        Ok(())
    }

    /// `Matrix.filter(physics)` — a new `Matrix` holding only the blocks **whose
    /// nature set contains** the given physics (`"mechanical"`, `"thermal"`,
    /// `"constraint"`, `"other"`, `"diffusion"`, `"radiation"`, `"acoustic"`,
    /// `"contact"`). The result is without values: call `assemble()` before solving.
    fn filter(&self, physics: Physics) -> Self {
        Self {
            inner: self.inner.filter(physics),
        }
    }

    /// `Matrix.exclude(physics)` — the complement of `filter`: a new `Matrix`
    /// holding only the blocks **whose nature set does not contain** the given
    /// physics. Composes with `filter`: `k.filter("thermal").exclude("constraint")`
    /// keeps the conduction blocks without the Dirichlet pair. Without values,
    /// like `filter`.
    fn exclude(&self, physics: Physics) -> Self {
        Self {
            inner: self.inner.exclude(physics),
        }
    }

    /// `Matrix.physics()` — the list of physics natures present across the
    /// matrix's blocks (first-seen, deduplicated). Empty if no block is tagged;
    /// several tags when the matrix aggregates several physics (e.g. a heat model
    /// with a Dirichlet → `["thermal", "constraint"]`).
    fn physics(&self) -> Vec<String> {
        self.inner
            .physics()
            .iter()
            .map(|p| p.name().to_string())
            .collect()
    }

    /// Number of rows: the distinct (node, dual) pairs of the blocks, read
    /// off the blocks, assembled or not.
    #[getter]
    fn n_rows(&self) -> PyResult<usize> {
        Ok(self.inner.n_rows()?)
    }

    /// Number of columns: the distinct (node, primal) pairs of the blocks,
    /// read off the blocks, assembled or not.
    #[getter]
    fn n_cols(&self) -> PyResult<usize> {
        Ok(self.inner.n_cols()?)
    }

    /// Total number of stored entries across all blocks.
    #[getter]
    fn entry_count(&self) -> usize {
        self.inner.entry_count()
    }

    /// Estimated heap bytes of the matrix: the assembled CSR (a column index
    /// and a value per non-zero, an offset per row, a DOF key per row and
    /// column) plus whatever the blocks store. The **factorization is not
    /// counted** — it is the largest part by far, and faer keeps the size of
    /// its factors private.
    #[getter]
    fn memory_bytes(&self) -> usize {
        self.inner.memory_bytes()
    }

    /// Whether the assembled matrix satisfies `A[i][j] == A[j][i]`, by adding up
    /// what its blocks declare. A constraint's two rectangular blocks count as one
    /// symmetry when **both** are present, and as none when one has been sliced
    /// away.
    #[getter]
    fn symmetric(&self) -> bool {
        self.inner.symmetric()
    }

    /// The largest absolute value of the matrix's assembled coefficients.
    ///
    /// # Parameters
    ///
    /// - `order`: the norm's order; only `0`, the largest `|v|`, is
    ///   implemented.
    /// - `dual_vars`: the row variables (duals) to measure, the other rows
    ///   ignored; `None` takes every row. A name the matrix does not carry is
    ///   ignored; an empty list keeps nothing.
    /// - `primal_vars`: the column variables (primals), by the same rule.
    ///
    /// # Returns
    ///
    /// The norm, a `float`; `0.0` for a matrix without blocks, or keeping no
    /// coefficient; `nan` as soon as one coefficient kept is.
    ///
    /// # Raises
    ///
    /// `RuntimeError` for an `order` other than `0`, or on a matrix without
    /// assembled values (a computed block never assembled).
    #[pyo3(signature = (order = 0, dual_vars = None, primal_vars = None))]
    fn norm(
        &self,
        order: u32,
        dual_vars: Option<Vec<String>>,
        primal_vars: Option<Vec<String>>,
    ) -> PyResult<f64> {
        let duals = borrowed_names(&dual_vars);
        let primals = borrowed_names(&primal_vars);
        Ok(self
            .inner
            .norm(order, duals.as_deref(), primals.as_deref())?)
    }

    /// Variable (field) names across the whole matrix.
    fn field_names(&self) -> Vec<String> {
        self.inner.field_names()
    }

    /// `(node_id, field_name)` of each global row, in order.
    fn row_dofs(&self) -> PyResult<Vec<(u32, String)>> {
        Ok(self
            .inner
            .row_dofs()?
            .into_iter()
            .map(|(n, name)| (n.0, name))
            .collect())
    }

    /// `(node_id, field_name)` of each global column, in order.
    fn col_dofs(&self) -> PyResult<Vec<(u32, String)>> {
        Ok(self
            .inner
            .col_dofs()?
            .into_iter()
            .map(|(n, name)| (n.0, name))
            .collect())
    }

    /// Value at row `(row_node, row_field)`, column `(col_node, col_field)`.
    /// Raises on an unassembled matrix carrying a computed block, whose values
    /// do not exist yet.
    fn get(
        &self,
        row_node: PyRef<'_, PyNode>,
        row_field: &str,
        col_node: PyRef<'_, PyNode>,
        col_field: &str,
    ) -> PyResult<f64> {
        // An empty matrix has no `Coords`, and reads zero everywhere.
        let coords = self.inner.items().first().map(|b| b.read().coords());
        let (rn, cn) = (
            row_node.id_in(coords.as_ref())?,
            col_node.id_in(coords.as_ref())?,
        );
        Ok(self.inner.get(rn, row_field, cn, col_field)?)
    }

    /// `matrix / scalar` — a fresh `Matrix` whose blocks carry the divided
    /// `factor` (lazy), assembled if the matrix was. Raises `ZeroDivisionError`
    /// for a divisor of zero, and `ValueError` for one that is not finite:
    /// either would make every value of the result non-finite.
    fn __truediv__(&self, rhs: f64) -> PyResult<PyMatrix> {
        check_divisor(rhs, "matrix")?;
        Ok(PyMatrix {
            inner: &self.inner / rhs,
        })
    }

    /// `scalar * matrix` — the mirror of `matrix * scalar`.
    fn __rmul__(&self, lhs: f64) -> PyMatrix {
        PyMatrix {
            inner: &self.inner * lhs,
        }
    }

    /// `-matrix` — a fresh `Matrix` whose blocks carry the negated `factor`
    /// (lazy). Sugar for `matrix * -1.0`.
    fn __neg__(&self) -> PyMatrix {
        PyMatrix {
            inner: -&self.inner,
        }
    }

    /// List of `(row_node, row_field, col_node, col_field, value)` tuples: the
    /// values `get` reads. An assembled matrix lists its assembled values, row
    /// by row; an unassembled one lists the entries written in its blocks, in
    /// insertion order. Raises on an unassembled matrix carrying a computed
    /// block, as `get` does.
    fn entries(&self) -> PyResult<PyMatrixEntries> {
        Ok(self
            .inner
            .iter_entries()?
            .into_iter()
            .map(|(rn, rf, cn, cf, v)| (rn.0, rf, cn.0, cf, v))
            .collect())
    }
}

// Polymorphic product — **closed block**, undecorated on purpose (see
// `impl_aggregate_pymethods!`): its `.pyi` entries are the hand-written
// overloads submitted just below.
#[pymethods]
impl PyMatrix {
    /// `matrix * x` — either a matrix-vector product against a `NodeField` (`x`
    /// read at the matrix's column DOFs — on the matrix's own `Coords`, a node
    /// number only meaning something inside one — the result a fresh `NodeField` over its row
    /// DOFs; an empty field for a matrix without any block) or, for a `float`, a scalar scale: a fresh `Matrix` whose blocks
    /// carry the scaled `factor` (lazy — no value is rewritten). The scaled
    /// result is assembled if the matrix was.
    fn __mul__(&self, rhs: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        let py = rhs.py();
        if let Ok(field) = rhs.extract::<PyRef<'_, PyNodeField>>() {
            let inner = self.inner.mul_field(&field.inner)?;
            return Ok(Py::new(py, PyNodeField { inner })?.into_any());
        }
        let s: f64 = rhs.extract()?;
        let inner = &self.inner * s;
        Ok(Py::new(py, PyMatrix { inner })?.into_any())
    }
}

/// The right-hand side of a matrix sum, as a `Matrix` or a `SubMatrix`.
///
/// Kept as the borrowed alternatives rather than a materialised `Matrix`: the
/// sum shares its operands' blocks, and an aggregate is not cloneable anyway
/// (it carries the factorization cache).
enum SumOperand<'py> {
    Aggregate(PyRef<'py, PyMatrix>),
    Block(PyRef<'py, PySubMatrix>),
}

impl<'py> SumOperand<'py> {
    fn extract(rhs: &Bound<'py, PyAny>, op: &str) -> PyResult<Self> {
        if let Ok(m) = rhs.extract::<PyRef<'py, PyMatrix>>() {
            return Ok(Self::Aggregate(m));
        }
        if let Ok(b) = rhs.extract::<PyRef<'py, PySubMatrix>>() {
            return Ok(Self::Block(b));
        }
        Err(pyo3::exceptions::PyTypeError::new_err(format!(
            "{op}: the right-hand side must be a Matrix or a SubMatrix"
        )))
    }
}

// Polymorphic sum and difference — **closed block**, undecorated on purpose
// (see `impl_aggregate_pymethods!`): the `.pyi` entries are the hand-written
// overloads submitted below.
#[pymethods]
impl PyMatrix {
    /// `matrix + other` — the values each operand was assembled with, added
    /// over the union of their DOFs: ready to solve. Nothing is evaluated
    /// again, so a matrix built on one configuration and one built on another
    /// add as they are. Unlike `|`, a block handed over twice counts twice:
    /// `k + k` is `2k` where `k | k` is `k`. Raises if an operand carries a
    /// computed block that was never assembled, or stands on another `Coords`
    /// — a node number only means something inside one.
    fn __add__(&self, rhs: &Bound<'_, PyAny>) -> PyResult<PyMatrix> {
        let inner = match SumOperand::extract(rhs, "matrix + x")? {
            SumOperand::Aggregate(m) => (&self.inner + &m.inner)?,
            SumOperand::Block(b) => (&self.inner + &b.as_operand())?,
        };
        Ok(PyMatrix { inner })
    }

    /// `matrix - other` — as `+`, with the right-hand side negated.
    fn __sub__(&self, rhs: &Bound<'_, PyAny>) -> PyResult<PyMatrix> {
        let inner = match SumOperand::extract(rhs, "matrix - x")? {
            SumOperand::Aggregate(m) => (&self.inner - &m.inner)?,
            SumOperand::Block(b) => (&self.inner - &b.as_operand())?,
        };
        Ok(PyMatrix { inner })
    }
}

impl PySubMatrix {
    /// A copy of this block, alone in a one-block `Matrix`: the operand of a
    /// sum, as the Rust `&k + &block` builds it. No guard outlives the copy —
    /// the sum seals its blocks, and `b + b` hands the same one over twice.
    fn as_operand(&self) -> Matrix {
        let copy = (*self.handle.read()).clone();
        copy.into_matrix()
    }
}

// Same, on a block: `sub_matrix + x` yields the two-block `Matrix`.
#[pymethods]
impl PySubMatrix {
    /// `sub_matrix + other` — a fresh `Matrix` holding this block and the
    /// other operand's, as `Matrix.__add__` does.
    fn __add__(&self, rhs: &Bound<'_, PyAny>) -> PyResult<PyMatrix> {
        let inner = match SumOperand::extract(rhs, "sub_matrix + x")? {
            SumOperand::Aggregate(m) => (&self.as_operand() + &m.inner)?,
            SumOperand::Block(b) => (&self.as_operand() + &b.as_operand())?,
        };
        Ok(PyMatrix { inner })
    }

    /// `sub_matrix - other` — as `+`, with the right-hand side negated.
    fn __sub__(&self, rhs: &Bound<'_, PyAny>) -> PyResult<PyMatrix> {
        let inner = match SumOperand::extract(rhs, "sub_matrix - x")? {
            SumOperand::Aggregate(m) => (&self.as_operand() - &m.inner)?,
            SumOperand::Block(b) => (&self.as_operand() - &b.as_operand())?,
        };
        Ok(PyMatrix { inner })
    }

    /// `-sub_matrix` — a fresh block carrying the negated `factor` (lazy). No
    /// value is rewritten.
    fn __neg__(&self) -> PySubMatrix {
        PySubMatrix {
            handle: Handle::new(-&*self.handle.read()),
        }
    }
}

#[cfg(feature = "stub-gen")]
pyo3_stub_gen::inventory::submit! {
    pyo3_stub_gen::derive::gen_methods_from_python! { r#"
class PyMatrix:
    @overload
    def __mul__(self, rhs: pyo3_stub_gen.RustType["PyNodeField"]) -> pyo3_stub_gen.RustType["PyNodeField"]:
        """`matrix * x` → the matrix-vector product: `x` is read at the column
        DOFs of the matrix's own `Coords`, the result is a fresh `NodeField`
        over the row DOFs."""
    @overload
    def __mul__(self, rhs: float) -> pyo3_stub_gen.RustType["PyMatrix"]:
        """`matrix * scalar` → a fresh `Matrix`, its assembled values scaled
        and its blocks carrying the scaled `factor`."""
    "# }
}

#[cfg(feature = "stub-gen")]
pyo3_stub_gen::inventory::submit! {
    pyo3_stub_gen::derive::gen_methods_from_python! { r#"
class PyMatrix:
    def __add__(self, rhs: pyo3_stub_gen.RustType["PyMatrix"] | pyo3_stub_gen.RustType["PySubMatrix"]) -> pyo3_stub_gen.RustType["PyMatrix"]:
        """`matrix + other` → the values each operand was assembled with,
        added over the union of their DOFs: ready to solve. Nothing is
        evaluated again, so a matrix built on one configuration and one built
        on another add as they are. A block handed over twice counts twice:
        `k + k` is `2k` where `k | k` is `k`. Raises if an operand carries a
        computed block that was never assembled, or stands on another
        `Coords` — a node number only means something inside one."""
    def __sub__(self, rhs: pyo3_stub_gen.RustType["PyMatrix"] | pyo3_stub_gen.RustType["PySubMatrix"]) -> pyo3_stub_gen.RustType["PyMatrix"]:
        """`matrix - other` → as `+`, with the right-hand side negated."""
    "# }
}

#[cfg(feature = "stub-gen")]
pyo3_stub_gen::inventory::submit! {
    pyo3_stub_gen::derive::gen_methods_from_python! { r#"
class PySubMatrix:
    def __add__(self, rhs: pyo3_stub_gen.RustType["PyMatrix"] | pyo3_stub_gen.RustType["PySubMatrix"]) -> pyo3_stub_gen.RustType["PyMatrix"]:
        """`sub_matrix + other` → this block and the other operand added, as
        `Matrix.__add__` does; a literal block's values are its own."""
    def __sub__(self, rhs: pyo3_stub_gen.RustType["PyMatrix"] | pyo3_stub_gen.RustType["PySubMatrix"]) -> pyo3_stub_gen.RustType["PyMatrix"]:
        """`sub_matrix - other` → as `+`, with the right-hand side negated."""
    def __neg__(self) -> pyo3_stub_gen.RustType["PySubMatrix"]:
        """`-sub_matrix` → a fresh block carrying the negated `factor`
        (lazy — no value is rewritten)."""
    "# }
}

crate::impl_aggregate_pymethods!(
    PyMatrix,
    PySubMatrix,
    "Matrix",
    sub_matrix,
    Matrix,
    r#"
class PyMatrix:
    @overload
    def __getitem__(self, key: int) -> pyo3_stub_gen.RustType["PySubMatrix"]:
        """`matrix[i]` → the `SubMatrix` view of block i (one rectangular COO
        block, with its row and column supports)."""
    @overload
    def __getitem__(self, key: slice) -> pyo3_stub_gen.RustType["PyMatrix"]:
        """`matrix[i:j:k]` → a fresh `Matrix` holding the sliced blocks, shared
        with this one (no deep copy)."""
    def __or__(self, other: pyo3_stub_gen.RustType["PyMatrix"] | pyo3_stub_gen.RustType["PySubMatrix"]) -> pyo3_stub_gen.RustType["PyMatrix"]:
        """`matrix | other` → a fresh `Matrix` holding the blocks of both, in
        first-seen order and deduplicated by object identity. Assemble the global
        operator this way; the result has no values, call `assemble()` before
        solving."""
    def __ror__(self, other: pyo3_stub_gen.RustType["PySubMatrix"]) -> pyo3_stub_gen.RustType["PyMatrix"]:
        """`sub_matrix | matrix` — the mirror of `matrix | sub_matrix`,
        differing only in that the lone block comes first."""
    "#,
    r#"
class PySubMatrix:
    def __or__(self, other: pyo3_stub_gen.RustType["PySubMatrix"]) -> pyo3_stub_gen.RustType["PyMatrix"]:
        """`sub_matrix | sub_matrix` → a fresh `Matrix` holding both blocks."""
    "#
);
crate::impl_dump_pymethod!(handle PySubMatrix, handle);
