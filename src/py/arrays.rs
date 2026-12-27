//! Reading a Python array without copying it.
//!
//! gmsh hands its node table and connectivity over as numpy arrays — and those
//! are *views* on gmsh's own memory, not copies (`gmsh.py` wraps the C pointer
//! with `numpy.ctypeslib.as_array` and frees it from a weakref finalizer). It
//! would be a shame to then walk them element by element through CPython.
//!
//! So we take the **buffer protocol** (PEP 3118): one call gives the raw
//! pointer, the item format and the shape, and holds the exporter to its
//! promise not to move the block while the view is held. That is what
//! [`pyo3::buffer::PyBuffer`] wraps, and why the crate's `abi3` floor is
//! CPython 3.11 — `PyObject_GetBuffer` entered the limited API only there.
//!
//! Not everything implements the protocol: a plain `list` does not, and gmsh
//! falls back to lists when numpy is absent. Those go through pyo3's ordinary
//! sequence conversion instead, which copies. Callers see a `&[T]` either way.
//!
//! The same protocol works the other way: pyrucast lends its own memory,
//! read-only. A [`PyArray`] lends the buffer an export built; a field zone
//! lends its values through `lend_values`, which is safe because a field does
//! not change once it is created.

use crate::handle::Handle;
use pyo3::buffer::{Element, PyBuffer};
use pyo3::exceptions::PyBufferError;
use pyo3::ffi;
use pyo3::prelude::*;
use std::ffi::{c_int, c_void, CStr};

/// A slice that is either borrowed straight from a Python buffer or owned
/// because the object had no buffer to lend.
///
/// [`Borrowed::as_slice`] is what most callers need, and [`Borrowed::shape`]
/// the dimensions of the block; which arm they got is a performance detail,
/// not a semantic one.
pub enum Borrowed<'a, T: Element> {
    /// A view on the exporter's memory. Nothing was copied.
    View {
        /// Read for its shape only: while this lives, the exporter has
        /// promised not to move or free the block. Releasing it early would
        /// leave `view` resting on nothing but the argument that no Python code
        /// can run in between — true today, and one future edit away from
        /// being false.
        guard: PyBuffer<T>,
        view: &'a [T],
    },
    /// A copy, because the object exposes no buffer (a `list`, a `tuple`…),
    /// with the sizes of its dimensions.
    Owned { values: Vec<T>, shape: Vec<usize> },
}

impl<T: Element> Borrowed<'_, T> {
    pub fn as_slice(&self) -> &[T] {
        match self {
            Self::View { view, .. } => view,
            Self::Owned { values, .. } => values,
        }
    }

    /// The sizes of the block's dimensions, the last one varying fastest: the
    /// exporter's shape for a view, the lengths of the nested lists for a copy.
    pub fn shape(&self) -> &[usize] {
        match self {
            Self::View { guard, .. } => guard.shape(),
            Self::Owned { shape, .. } => shape,
        }
    }
}

/// Borrow `obj`'s contents as a contiguous `&[T]`, copying only if it exposes
/// no buffer.
///
/// The buffer path is taken when the object exports a **C-contiguous** block
/// of at least one dimension whose item format matches `T` — which is what
/// numpy gives for a plain array of the matching dtype, of any shape. The
/// slice runs through it in memory order, the last dimension fastest; a
/// caller that reads the block flat reads `a` as it would read `a.ravel()`.
/// Anything else (a list, a strided view, a mismatched dtype) falls back to
/// `extract()`, so a caller never has to care which it got.
///
/// The returned slice borrows from `obj`, so it cannot outlive the reference
/// the caller holds.
pub fn borrow<'a, T>(obj: &'a Bound<'_, PyAny>) -> PyResult<Borrowed<'a, T>>
where
    T: Element + Copy + for<'b, 'py> FromPyObject<'b, 'py>,
{
    if let Ok(guard) = PyBuffer::<T>::get(obj)
        && guard.dimensions() >= 1
        && guard.is_c_contiguous()
        && let Some(cells) = guard.as_slice(obj.py())
    {
        let (ptr, len) = (cells.as_ptr(), cells.len());
        // SAFETY: `ReadOnlyCell<T>` is `#[repr(transparent)]` over
        // `UnsafeCell<T>`, itself `#[repr(transparent)]` over `T`, so the two
        // slices have the same layout. The block belongs to the exporter, not
        // to `guard`, so moving `guard` into the returned value leaves the
        // pointer valid — and `guard` living exactly as long as the view is
        // what keeps the exporter from moving it. Read only, never written.
        let view = unsafe { std::slice::from_raw_parts(ptr.cast::<T>(), len) };
        return Ok(Borrowed::View { guard, view });
    }
    let values = obj.extract::<Vec<T>>()?;
    let shape = vec![values.len()];
    Ok(Borrowed::Owned { values, shape })
}

/// Borrow the values a field constructor is given: a C-contiguous float64
/// array of any shape, without a copy, or a list of numbers, copied — nested as
/// the array would be, `[[1.0, 2.0], [3.0, 4.0]]` for the shape `(2, 2)`.
///
/// An array of another type or layout is **refused** rather than read element
/// by element: the message says how to convert it.
pub(crate) fn borrow_values<'a>(obj: &'a Bound<'_, PyAny>) -> PyResult<Borrowed<'a, f64>> {
    if let Ok(untyped) = pyo3::buffer::PyUntypedBuffer::get(obj) {
        let usable = untyped
            .as_typed::<f64>()
            .is_ok_and(|b| b.dimensions() >= 1 && b.is_c_contiguous());
        drop(untyped);
        if !usable {
            return Err(pyo3::exceptions::PyTypeError::new_err(
                "values: expected a C-contiguous float64 array; \
                 numpy.ascontiguousarray(values, dtype=float) gives one",
            ));
        }
        return borrow::<f64>(obj);
    }
    let mut values = Vec::new();
    let shape = read_nested(obj, 3, &mut values)?;
    Ok(Borrowed::Owned { values, shape })
}

/// Append the numbers of `obj`, a list nested at most `depth` times, to
/// `values` and return the sizes of its dimensions. Lists of different lengths
/// at one level are refused.
fn read_nested(
    obj: &Bound<'_, PyAny>,
    depth: usize,
    values: &mut Vec<f64>,
) -> PyResult<Vec<usize>> {
    // A list of numbers is read in one go: one Python object per number is
    // several times slower.
    if depth > 0
        && let Ok(row) = obj.extract::<Vec<f64>>()
    {
        values.extend_from_slice(&row);
        return Ok(vec![row.len()]);
    }
    match obj.extract::<f64>() {
        Ok(value) => {
            values.push(value);
            return Ok(Vec::new());
        }
        Err(e) if depth == 0 => return Err(e),
        Err(_) => {}
    }
    let mut count = 0;
    let mut inner: Option<Vec<usize>> = None;
    // A sequence only: a `set` or a `dict` has no order to give the values in.
    for item in obj.extract::<Vec<Bound<'_, PyAny>>>()? {
        let shape = read_nested(&item, depth - 1, values)?;
        if *inner.get_or_insert_with(|| shape.clone()) != shape {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "values: nested lists of different lengths",
            ));
        }
        count += 1;
    }
    Ok([count]
        .into_iter()
        .chain(inner.unwrap_or_default())
        .collect())
}

/// Check the shape of a field constructor's `values` against its zone: `rows`
/// (the nodes, or the cells and their Gauss points), then one entry per
/// component — that last dimension omitted when there is one component.
pub(crate) fn check_values_shape(shape: &[usize], rows: &[usize], n_comp: usize) -> PyResult<()> {
    let full: Vec<usize> = rows.iter().copied().chain([n_comp]).collect();
    if shape == full.as_slice() || (n_comp == 1 && shape == rows) {
        return Ok(());
    }
    let show = |s: &[usize]| {
        let parts: Vec<String> = s.iter().map(usize::to_string).collect();
        if s.len() == 1 {
            format!("({},)", parts[0])
        } else {
            format!("({})", parts.join(", "))
        }
    };
    Err(pyo3::exceptions::PyValueError::new_err(format!(
        "values: shape {} does not match the zone, which takes {}{}",
        show(shape),
        show(&full),
        if n_comp == 1 {
            format!(" or {}", show(rows))
        } else {
            String::new()
        }
    )))
}

// ─── Arrays out ──────────────────────────────────────────────────────────────

/// The struct-module code numpy reads as its canonical `int64`: `"l"` where a
/// C `long` has 64 bits (Linux, macOS), `"q"` where it has 32 (Windows).
/// Handing `"q"` everywhere would give `longlong` arrays, which some consumers
/// (medcoupling) refuse as "not INT64" although the bytes are identical.
const INT64_FORMAT: &std::ffi::CStr = if std::mem::size_of::<std::ffi::c_long>() == 8 {
    c"l"
} else {
    c"q"
};
const INT64_CODE: &str = if std::mem::size_of::<std::ffi::c_long>() == 8 {
    "l"
} else {
    "q"
};

/// What a [`PyArray`] owns: the buffer an exporter built, moved in whole.
pub enum ArrayData {
    F64(Vec<f64>),
    I64(Vec<i64>),
}

/// A read-only one-dimensional array handed out by pyrucast — node tags,
/// coordinates, connectivities, field values.
///
/// It **owns** the buffer the export built and lends it through the buffer
/// protocol: `numpy.asarray(a)` and `memoryview(a)` read it **without a
/// copy**, and pyrucast does not need numpy for that. `list(a)` or
/// `a.tolist()` copy it into Python numbers.
#[cfg_attr(feature = "stub-gen", pyo3_stub_gen::derive::gen_stub_pyclass)]
#[pyclass(frozen, name = "Array")]
pub struct PyArray {
    data: ArrayData,
    /// Element count, as the buffer protocol wants it: `shape` points here.
    len: isize,
}

impl PyArray {
    pub fn f64(values: Vec<f64>) -> Self {
        let len = values.len() as isize;
        Self {
            data: ArrayData::F64(values),
            len,
        }
    }

    pub fn i64(values: Vec<i64>) -> Self {
        let len = values.len() as isize;
        Self {
            data: ArrayData::I64(values),
            len,
        }
    }
}

#[cfg_attr(feature = "stub-gen", pyo3_stub_gen::derive::gen_stub_pymethods)]
#[pymethods]
impl PyArray {
    fn __len__(&self) -> usize {
        self.len as usize
    }

    /// Item `i` (negative counts from the end) — what makes the array a
    /// sequence, so `list(a)` and `for x in a` work. Slow per element: bulk
    /// reads go through `numpy.asarray(a)`.
    fn __getitem__<'py>(&self, py: Python<'py>, i: isize) -> PyResult<Bound<'py, PyAny>> {
        let k = if i < 0 { i + self.len } else { i };
        if k < 0 || k >= self.len {
            return Err(pyo3::exceptions::PyIndexError::new_err(
                "Array index out of range",
            ));
        }
        let k = k as usize;
        match &self.data {
            ArrayData::F64(v) => Ok(v[k].into_pyobject(py)?.into_any()),
            ArrayData::I64(v) => Ok(v[k].into_pyobject(py)?.into_any()),
        }
    }

    /// The item format of the buffer: `"d"` (float64), or the int64 code of
    /// the platform (`"l"` where a C `long` is 64-bit, `"q"` elsewhere).
    #[getter]
    fn format(&self) -> &'static str {
        match self.data {
            ArrayData::F64(_) => "d",
            ArrayData::I64(_) => INT64_CODE,
        }
    }

    /// A copy as a Python list.
    fn tolist<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        match &self.data {
            ArrayData::F64(v) => v.into_pyobject(py).map(Bound::into_any),
            ArrayData::I64(v) => v.into_pyobject(py).map(Bound::into_any),
        }
    }

    fn __repr__(&self) -> String {
        format!("Array(len={}, format='{}')", self.len, self.format())
    }
}

// The buffer protocol, kept out of the stub: its raw pointers mean nothing to
// a type checker, and `numpy.asarray` / `memoryview` are how it is used.
#[pymethods]
impl PyArray {
    /// Lend the buffer, read-only, one-dimensional, C-contiguous.
    ///
    /// # Safety
    ///
    /// Called by CPython with a valid `view`. The pointers stored in it — the
    /// data, `shape` (this object's `len`) and the static format string — stay
    /// valid while `view.obj` holds a reference to this object, which the
    /// protocol guarantees until the view is released; the object is frozen,
    /// so neither the vector nor `len` can move or change meanwhile.
    unsafe fn __getbuffer__(
        slf: Bound<'_, Self>,
        view: *mut ffi::Py_buffer,
        flags: c_int,
    ) -> PyResult<()> {
        let this = slf.get();
        check_request(view, flags, &[this.len], "pyrucast arrays")?;
        let (buf, format): (*const c_void, &'static CStr) = match &this.data {
            ArrayData::F64(v) => (v.as_ptr().cast(), c"d"),
            ArrayData::I64(v) => (v.as_ptr().cast(), INT64_FORMAT),
        };
        // SAFETY: see the method's contract above. In one dimension the step is
        // the item size, so `strides` points at `view.itemsize` itself.
        unsafe {
            fill_view(
                view,
                flags,
                Block {
                    buf,
                    format,
                    ndim: 1,
                    shape: std::ptr::addr_of!(this.len).cast_mut(),
                    strides: std::ptr::addr_of_mut!((*view).itemsize),
                },
                std::ptr::null_mut(),
                slf.into_any(),
            );
        }
        Ok(())
    }
}

// ─── Lending a zone's values ─────────────────────────────────────────────────

/// Refuse what a lent block cannot give: a null view, a **writable** view
/// (everything pyrucast lends is read-only), or a Fortran-ordered one of a
/// block that is C-ordered in more than one non-trivial dimension.
fn check_request(
    view: *mut ffi::Py_buffer,
    flags: c_int,
    shape: &[isize],
    what: &str,
) -> PyResult<()> {
    if view.is_null() {
        return Err(PyBufferError::new_err("View is null"));
    }
    if (flags & ffi::PyBUF_WRITABLE) == ffi::PyBUF_WRITABLE {
        return Err(PyBufferError::new_err(format!("{what} are read-only")));
    }
    if (flags & ffi::PyBUF_F_CONTIGUOUS) == ffi::PyBUF_F_CONTIGUOUS
        && shape.iter().filter(|&&n| n > 1).count() > 1
    {
        return Err(PyBufferError::new_err(format!(
            "{what} are C-contiguous, not Fortran-contiguous"
        )));
    }
    Ok(())
}

/// A read-only, C-contiguous block of 8-byte items, as a view describes it.
struct Block {
    buf: *const c_void,
    format: &'static CStr,
    ndim: c_int,
    /// `ndim` sizes and `ndim` steps in bytes; both stay valid until the
    /// view is released.
    shape: *mut isize,
    strides: *mut isize,
}

/// Fill `view` with `block`, giving the reader what its `flags` ask for: the
/// format with `PyBUF_FORMAT`, the shape with `PyBUF_ND`, the steps with
/// `PyBUF_STRIDES`. A reader asking for none sees the block as flat bytes.
///
/// # Safety
///
/// `view` is the valid `Py_buffer` CPython hands to `__getbuffer__`, already
/// checked by [`check_request`]. What `block` points at stays valid until the
/// view is released, `internal` is what `__releasebuffer__` will find in
/// `view.internal`, and `owner` — stored in `view.obj` — keeps the exporter
/// alive until then.
unsafe fn fill_view(
    view: *mut ffi::Py_buffer,
    flags: c_int,
    block: Block,
    internal: *mut c_void,
    owner: Bound<'_, PyAny>,
) {
    const ITEMSIZE: isize = 8;
    let wants = |flag: c_int| (flags & flag) == flag;
    // SAFETY: the caller's contract.
    unsafe {
        let count: isize = (0..block.ndim as usize)
            .map(|k| *block.shape.add(k))
            .product();
        (*view).buf = block.buf.cast_mut();
        (*view).len = count * ITEMSIZE;
        (*view).readonly = 1;
        (*view).itemsize = ITEMSIZE;
        (*view).format = if wants(ffi::PyBUF_FORMAT) {
            block.format.as_ptr().cast_mut()
        } else {
            std::ptr::null_mut()
        };
        let nd = wants(ffi::PyBUF_ND);
        (*view).ndim = if nd { block.ndim } else { 1 };
        (*view).shape = if nd {
            block.shape
        } else {
            std::ptr::null_mut()
        };
        (*view).strides = if wants(ffi::PyBUF_STRIDES) {
            block.strides
        } else {
            std::ptr::null_mut()
        };
        (*view).suboffsets = std::ptr::null_mut();
        (*view).internal = internal;
        (*view).obj = owner.into_ptr();
    }
}

/// What one buffer view on a zone keeps until CPython releases it: the arrays
/// `view.shape` and `view.strides` point into (the first `ndim` entries of each
/// are used). It lives boxed in `view.internal`, the one member of the view
/// CPython leaves to the exporter.
struct KeptByView {
    shape: [isize; 3],
    strides: [isize; 3],
}

/// Lend the `f64` values of the object behind `handle` to `view`, read-only
/// and without a copy, until CPython calls [`release_values`].
///
/// `layout` reads, under the read lock, where the values start and the sizes
/// of their first `ndim` dimensions (at most 3), the last one varying fastest.
/// The lock is released at once: nothing writes a field that Python holds.
///
/// # Safety
///
/// `view` is the valid `Py_buffer` CPython hands to `__getbuffer__`, and
/// `owner` the Python object it is asked of, which holds `handle`: the view
/// holds `owner`, hence the object. Its values are neither written nor
/// reallocated once Python holds it.
pub(crate) unsafe fn lend_values<T>(
    view: *mut ffi::Py_buffer,
    flags: c_int,
    owner: Bound<'_, PyAny>,
    handle: &Handle<T>,
    what: &str,
    layout: impl FnOnce(&T) -> (*const f64, [usize; 3], usize),
) -> PyResult<()> {
    let (buf, dims, ndim) = layout(&handle.read());
    let mut shape = [0isize; 3];
    let mut strides = [0isize; 3];
    let mut step = 8isize;
    for k in (0..ndim).rev() {
        shape[k] = dims[k] as isize;
        strides[k] = step;
        step *= shape[k];
    }
    check_request(view, flags, &shape[..ndim], what)?;
    let kept = Box::into_raw(Box::new(KeptByView { shape, strides }));
    // SAFETY: the box lives until `release_values`, so the shape and steps the
    // view points into do too; the caller's contract covers the rest.
    unsafe {
        fill_view(
            view,
            flags,
            Block {
                buf: buf.cast(),
                format: c"d",
                ndim: ndim as c_int,
                shape: (*kept).shape.as_mut_ptr(),
                strides: (*kept).strides.as_mut_ptr(),
            },
            kept.cast(),
            owner,
        );
    }
    Ok(())
}

/// End a view opened by [`lend_values`]: free its box.
///
/// # Safety
///
/// `view` is a view [`lend_values`] filled, released once.
pub(crate) unsafe fn release_values(view: *mut ffi::Py_buffer) {
    // SAFETY: the caller's contract — `internal` is the box `lend_values` made.
    unsafe {
        drop(Box::from_raw((*view).internal.cast::<KeptByView>()));
    }
}
