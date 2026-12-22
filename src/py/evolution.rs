//! Python wrappers for [`crate::containers::evolution::SubEvolution`] and
//! [`crate::containers::evolution::Evolution`].

use crate::containers::element_field::ElementField;
use crate::containers::evolution::{
    default_abscissa_types, Evolution, Input, OutOfRange, SubEvolution,
};
use crate::containers::node_field::NodeField;
use crate::py::element_field::{PyElementField, PySubElementField};
use crate::py::finite_element_space::{PyFiniteElementSpace, PySubFiniteElementSpace};
// Used by the viz-gated `plot` methods and — even without `viz` — by the
// `gen_stub_pymethods` macro, which reads those methods' signatures to emit
// the `.pyi` stub. Hence the import must also be present under `stub-gen`.
use crate::handle::Handle;
#[cfg(any(feature = "viz", feature = "stub-gen"))]
use crate::py::mesh::PyMesh;
use crate::py::node_field::{PyNodeField, PySubNodeField};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyList, PyTuple};

// ─── Helpers ────────────────────────────────────────────────────────────────

/// One abscissa: a float for a curve, a tuple (or list) of floats for a table.
fn extract_abscissa(x: &Bound<'_, PyAny>) -> PyResult<Vec<f64>> {
    if let Ok(v) = x.extract::<f64>() {
        return Ok(vec![v]);
    }
    x.extract::<Vec<f64>>().map_err(|_| {
        PyTypeError::new_err("an abscissa is a float, or a tuple of floats for a table")
    })
}

/// The variable names: a name for a curve, a sequence of names for a table.
fn extract_abscissa_types(types: &Bound<'_, PyAny>) -> PyResult<Vec<String>> {
    match types.extract::<String>() {
        Ok(name) => Ok(vec![name]),
        Err(_) => types.extract::<Vec<String>>().map_err(|_| {
            PyTypeError::new_err("abscissa_type is a name, or a sequence of names for a table")
        }),
    }
}

/// The variable names handed back: a name for a curve, a tuple of names for a
/// table; `None` only for an empty evolution.
fn abscissa_types_to_py(py: Python<'_>, types: &[String]) -> PyResult<Py<PyAny>> {
    Ok(match types {
        [] => py.None(),
        [one] => one.into_pyobject(py)?.into_any().unbind(),
        many => PyTuple::new(py, many)?.into_any().unbind(),
    })
}

/// The uniform values `x` stands for, when it is not a field: a list of
/// `(name, value)` pairs as given; a float, the default variable `absc1`; a
/// tuple of floats, `absc1`, `absc2`, … in order. `None` when `x` is none of
/// these.
fn extract_uniform(x: &Bound<'_, PyAny>) -> Option<Vec<(String, f64)>> {
    if let Ok(named) = x.extract::<Vec<(String, f64)>>() {
        return Some(named);
    }
    let numbers = match x.extract::<f64>() {
        Ok(v) => vec![v],
        Err(_) => x.extract::<Vec<f64>>().ok()?,
    };
    Some(
        default_abscissa_types(numbers.len())
            .into_iter()
            .zip(numbers)
            .collect(),
    )
}

/// Borrow owned `(name, value)` pairs as the [`Input::Uniform`] slice.
fn as_named(values: &[(String, f64)]) -> Vec<(&str, f64)> {
    values.iter().map(|(n, v)| (n.as_str(), *v)).collect()
}

const UNIFORM_FORMS: &str =
    "a list of (name, value) pairs, a float (the variable absc1) or a tuple of floats \
     (absc1, absc2, …)";

// ─── SubEvolution (view + builder) ──────────────────────────────────────────

/// One tabulated curve or table: a sorted list of abscissas with the matching
/// values — all floats (a law), all `SubNodeField`s or all `SubElementField`s
/// — interpolated linearly.
///
/// Build with `SubEvolution(samples, out_of_range="error")` where `samples`
/// is a list of `(abscissa, value)` pairs; compose several curves into an
/// `Evolution` with `|`.
#[cfg_attr(feature = "stub-gen", pyo3_stub_gen::derive::gen_stub_pyclass)]
#[pyclass(name = "SubEvolution")]
pub struct PySubEvolution {
    pub(crate) handle: Handle<SubEvolution>,
}

#[cfg_attr(feature = "stub-gen", pyo3_stub_gen::derive::gen_stub_pymethods)]
#[pymethods]
impl PySubEvolution {
    /// `SubEvolution(samples, out_of_range="error", abscissa_type=None,
    /// ordinate_type=None, support=None)` — one curve, or one table.
    ///
    /// - `samples`: a list of `(abscissa, value)`. The abscissa is a float for
    ///   a curve, a tuple of floats for a table of several variables
    ///   (`((T, phi), value)`). On a full grid — every combination of the values
    ///   of each variable — the interpolation is multilinear. Any other samples,
    ///   whatever their arrangement, are joined into triangles (tetrahedra for three
    ///   variables) and the interpolation is linear in each; they must not be
    ///   aligned, and those too close or too nearly aligned for rounding to
    ///   tell apart are refused when the table is read. The order of the
    ///   samples does not matter, nor does that of the variables once they are
    ///   named. The values are all floats, all `SubNodeField`s or all
    ///   `SubElementField`s on one support; fields are **shared**, not copied:
    ///   a field changed afterwards changes the table (`field * 1.0` freezes a
    ///   value).
    /// - `out_of_range`: `"error"` (default), `"clamp"` or `"extrapolate"`. A
    ///   table that is not a full grid applies it outside the triangles, where
    ///   `"clamp"` takes their nearest point, each variable counted over its
    ///   range (and brought back to a million ranges when farther), and
    ///   `"extrapolate"` is refused.
    /// - `abscissa_type`: the name of each variable — a name, or a tuple of
    ///   names for a table. It is what the curve reads from its input. `None`
    ///   names them `absc1`, `absc2`, … from the number of variables.
    /// - `ordinate_type`: what a law gives — the component it produces. `None`
    ///   names it `"value"` on a table of floats; a table of fields has none,
    ///   its components naming its values.
    /// - `support`: the `SubFiniteElementSpace` at whose Gauss points a law
    ///   applies; `None`, wherever it is handed a zone. Floats only.
    #[new]
    #[pyo3(signature = (samples, out_of_range=None, abscissa_type=None, ordinate_type=None, support=None))]
    fn py_new(
        py: Python<'_>,
        samples: Vec<(Py<PyAny>, Py<PyAny>)>,
        out_of_range: Option<OutOfRange>,
        abscissa_type: Option<Py<PyAny>>,
        ordinate_type: Option<String>,
        support: Option<PyRef<'_, PySubFiniteElementSpace>>,
    ) -> PyResult<Self> {
        let oor = out_of_range.unwrap_or(OutOfRange::Error);
        let abscissas: Vec<Vec<f64>> = samples
            .iter()
            .map(|(x, _)| extract_abscissa(x.bind(py)))
            .collect::<PyResult<_>>()?;
        let first = samples.first().map(|(_, v)| v.bind(py));
        let mut sub = match first {
            Some(v) if v.extract::<PyRef<PySubNodeField>>().is_ok() => {
                let mut pairs = Vec::with_capacity(samples.len());
                for (x, (_, v)) in abscissas.into_iter().zip(&samples) {
                    let f = v.bind(py).extract::<PyRef<PySubNodeField>>().map_err(|_| {
                        PyTypeError::new_err(
                            "SubEvolution: every value is a SubNodeField like the first",
                        )
                    })?;
                    pairs.push((x, f.handle.clone()));
                }
                SubEvolution::from_node_fields(pairs, oor)?
            }
            Some(v) if v.extract::<PyRef<PySubElementField>>().is_ok() => {
                let mut pairs = Vec::with_capacity(samples.len());
                for (x, (_, v)) in abscissas.into_iter().zip(&samples) {
                    let f = v
                        .bind(py)
                        .extract::<PyRef<PySubElementField>>()
                        .map_err(|_| {
                            PyTypeError::new_err(
                                "SubEvolution: every value is a SubElementField like the first",
                            )
                        })?;
                    pairs.push((x, f.handle.clone()));
                }
                SubEvolution::from_element_fields(pairs, oor)?
            }
            _ => {
                let mut pairs = Vec::with_capacity(samples.len());
                for (x, (_, v)) in abscissas.into_iter().zip(&samples) {
                    let f = v.bind(py).extract::<f64>().map_err(|_| {
                        PyTypeError::new_err(
                            "evolution value must be a float, a SubNodeField or a SubElementField",
                        )
                    })?;
                    pairs.push((x, f));
                }
                SubEvolution::from_scalars(pairs, oor)?
            }
        };
        // `None` keeps the names the table computed.
        if let Some(t) = abscissa_type {
            sub.set_abscissa_types(extract_abscissa_types(t.bind(py))?)?;
        }
        if let Some(t) = ordinate_type {
            sub.set_ordinate_type(t)?;
        }
        if let Some(s) = support {
            sub.set_support(Some(s.handle.clone()))?;
        }
        Ok(Self {
            handle: Handle::new(sub),
        })
    }

    /// The name of each variable: a name for a curve, a tuple of names for a
    /// table. Never `None`: unnamed, they are `absc1`, `absc2`, …
    fn abscissa_type(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        abscissa_types_to_py(py, self.handle.read().abscissa_types())
    }

    /// What a law gives (`"value"` unless named); `None` on a table of fields.
    fn ordinate_type(&self) -> Option<String> {
        self.handle.read().ordinate_type().map(str::to_string)
    }

    /// The `SubFiniteElementSpace` at whose Gauss points a law applies, or
    /// `None` — a law that applies wherever it is handed a zone, or a table of
    /// fields.
    fn support(&self) -> Option<PySubFiniteElementSpace> {
        self.handle
            .read()
            .support()
            .map(|s| PySubFiniteElementSpace { handle: s.clone() })
    }

    /// A copy of this curve whose variable `old` is named `new`; this one
    /// keeps its names, and a table of fields shares its fields with it.
    /// Raises if the curve reads no `old`, or already reads a `new`.
    fn rename_abscissa(&self, old: &str, new: &str) -> PyResult<Self> {
        Ok(Self {
            handle: Handle::new(self.handle.read().rename_abscissa(old, new)?),
        })
    }

    /// Number of samples.
    fn __len__(&self) -> usize {
        self.handle.read().len()
    }

    /// The sorted abscissas: floats for a curve, tuples of floats for a table
    /// (in lexicographic order).
    fn abscissas(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let sub = self.handle.read();
        if sub.dims() == 1 {
            return Ok(PyList::new(py, sub.abscissas())?.into_any().unbind());
        }
        let tuples: Vec<Bound<'_, PyTuple>> = sub
            .abscissas()
            .chunks(sub.dims())
            .map(|x| PyTuple::new(py, x))
            .collect::<PyResult<_>>()?;
        Ok(PyList::new(py, tuples)?.into_any().unbind())
    }

    /// The stored out-of-range policy name.
    #[getter]
    fn out_of_range(&self) -> String {
        self.handle.read().out_of_range().name().to_string()
    }

    /// The value of a law at `x`, a float.
    ///
    /// `x` gives each variable its value, read by name: a list of
    /// `(name, value)` pairs (`[("T", 170.0)]`), a float (the variable
    /// `absc1`) or a tuple of floats (`absc1`, `absc2`, …). Names the curve
    /// does not read are ignored; a variable it reads and `x` lacks raises, as
    /// does a table that is not a full grid when rounding confuses its samples.
    /// `out_of_range` (`"error"` / `"clamp"` / `"extrapolate"`) overrides the
    /// stored policy for this query.
    #[pyo3(signature = (x, out_of_range=None))]
    fn interpolate_scalar(
        &self,
        py: Python<'_>,
        x: Py<PyAny>,
        out_of_range: Option<OutOfRange>,
    ) -> PyResult<f64> {
        let values = extract_uniform(x.bind(py)).ok_or_else(|| {
            PyTypeError::new_err(format!("interpolate_scalar expects {UNIFORM_FORMS}"))
        })?;
        Ok(self
            .handle
            .read()
            .interpolate_scalar(&as_named(&values), out_of_range)?)
    }

    /// A `SubNodeField`: a table of node fields at uniform values `x` (as for
    /// `interpolate_scalar`), or a law applied like `cos` to the
    /// `SubNodeField` `x` — its variables read from the components named like
    /// them, its output named after its ordinate, on the same support.
    #[pyo3(signature = (x, out_of_range=None))]
    fn interpolate_node_field(
        &self,
        py: Python<'_>,
        x: Py<PyAny>,
        out_of_range: Option<OutOfRange>,
    ) -> PyResult<PySubNodeField> {
        let x = x.bind(py);
        let sub = self.handle.read();
        let out = if let Ok(f) = x.extract::<PyRef<PySubNodeField>>() {
            sub.interpolate_node_field(Input::Field(&*f.handle.read()), out_of_range)?
        } else {
            let values = extract_uniform(x).ok_or_else(|| {
                PyTypeError::new_err(format!(
                    "interpolate_node_field expects a SubNodeField, or {UNIFORM_FORMS}"
                ))
            })?;
            sub.interpolate_node_field(Input::Uniform(&as_named(&values)), out_of_range)?
        };
        Ok(PySubNodeField {
            handle: Handle::new(out),
        })
    }

    /// A `SubElementField`: a table of element fields at uniform values `x`;
    /// a law at uniform values, as a constant zone on its support; or a law
    /// applied like `cos` to the `SubElementField` `x`, which must lie on the
    /// law's support when it has one.
    #[pyo3(signature = (x, out_of_range=None))]
    fn interpolate_element_field(
        &self,
        py: Python<'_>,
        x: Py<PyAny>,
        out_of_range: Option<OutOfRange>,
    ) -> PyResult<PySubElementField> {
        let x = x.bind(py);
        let sub = self.handle.read();
        let out = if let Ok(f) = x.extract::<PyRef<PySubElementField>>() {
            sub.interpolate_element_field(Input::Field(&*f.handle.read()), out_of_range)?
        } else {
            let values = extract_uniform(x).ok_or_else(|| {
                PyTypeError::new_err(format!(
                    "interpolate_element_field expects a SubElementField, or {UNIFORM_FORMS}"
                ))
            })?;
            sub.interpolate_element_field(Input::Uniform(&as_named(&values)), out_of_range)?
        };
        Ok(PySubElementField {
            handle: Handle::new(out),
        })
    }

    /// Plot this single curve — see `Evolution.plot`. A scalar curve draws an
    /// X-Y line; a field curve renders with a frame slider.
    /// `revolve` / `revolve_angle` sweep an axisymmetric plot into its body
    /// of revolution — see `SubMesh.plot`.
    #[cfg(feature = "viz")]
    #[pyo3(signature = (view=None, save=None, show_axes=true, mesh=None, component=None, vmin=None, vmax=None, cmap=None, smooth=4, frame=None, revolve=false, revolve_angle=360.0, x_label=None, y_label=None, title=None))]
    #[allow(clippy::too_many_arguments)]
    fn plot(
        &self,
        view: Option<(f64, f64, f64)>,
        save: Option<std::path::PathBuf>,
        show_axes: bool,
        mesh: Option<PyRef<'_, PyMesh>>,
        component: Option<String>,
        vmin: Option<f64>,
        vmax: Option<f64>,
        cmap: Option<crate::viz::Colormap>,
        smooth: usize,
        frame: Option<usize>,
        revolve: bool,
        revolve_angle: f64,
        x_label: Option<String>,
        y_label: Option<String>,
        title: Option<String>,
    ) -> PyResult<()> {
        let view = crate::py::build_view(view, show_axes, revolve, revolve_angle)?;
        let scale = crate::viz::ColorScale {
            cmap: cmap.unwrap_or_default(),
            vmin,
            vmax,
        };
        // Clone out so no read lock is held during rendering.
        let sub = (*self.handle.read()).clone();
        sub.plot(
            view,
            save.as_deref(),
            mesh.as_ref().map(|m| &m.inner),
            component.as_deref(),
            scale,
            smooth,
            frame,
            x_label.as_deref(),
            y_label.as_deref(),
            title.as_deref(),
        )?;
        Ok(())
    }
}

crate::impl_dump_pymethod!(handle PySubEvolution, handle);

// ─── Evolution (aggregate) ──────────────────────────────────────────────────

/// An aggregate of tabulated curves, interpolated linearly against named
/// variables (often time).
///
/// Build high-level with `Evolution(steps, out_of_range="error")` where each
/// step is `(abscissa, value)` and `value` is a whole `NodeField`,
/// `ElementField` or float (whole fields are transposed into one curve per
/// zone); or low-level by composing `SubEvolution`s with `|`. Index it
/// (`evolution[i]`) to reach a `SubEvolution`. The out-of-range policy belongs
/// to each curve (`evolution[i].out_of_range`); the evolution has none.
#[cfg_attr(feature = "stub-gen", pyo3_stub_gen::derive::gen_stub_pyclass)]
#[pyclass(name = "Evolution")]
pub struct PyEvolution {
    pub(crate) inner: Evolution,
}

#[cfg_attr(feature = "stub-gen", pyo3_stub_gen::derive::gen_stub_pymethods)]
#[pymethods]
impl PyEvolution {
    /// The abscissas every zone shares — the times of a series. Raises if
    /// the zones tabulate at different abscissas.
    fn shared_abscissas(&self) -> PyResult<Vec<f64>> {
        Ok(self.inner.shared_abscissas()?)
    }

    /// The tabulated values as whole fields, one per shared abscissa: a
    /// `list[NodeField]` or a `list[ElementField]` — the tabulated fields
    /// themselves, shared, not copies. Raises for scalars.
    fn frames(&self, py: Python<'_>) -> PyResult<Vec<Py<PyAny>>> {
        use crate::containers::evolution::ValueKind;
        let n = self.inner.frame_count()?;
        match self.inner.kind()? {
            ValueKind::Node => (0..n)
                .map(|k| {
                    Ok(Py::new(
                        py,
                        PyNodeField {
                            inner: self.inner.node_frame(k)?,
                        },
                    )?
                    .into_any())
                })
                .collect(),
            ValueKind::Element => (0..n)
                .map(|k| {
                    Ok(Py::new(
                        py,
                        PyElementField {
                            inner: self.inner.element_frame(k)?,
                        },
                    )?
                    .into_any())
                })
                .collect(),
            ValueKind::Scalar => Err(PyTypeError::new_err(
                "frames: this evolution tabulates scalars, not fields",
            )),
        }
    }

    /// `Evolution(steps, out_of_range="error", abscissa_type=None,
    /// ordinate_type=None, support=None)` — build from whole values tabulated
    /// at each abscissa.
    ///
    /// - `steps`: a list of `(abscissa, value)` where `value` is a float, a
    ///   `NodeField` or an `ElementField`; the kind is taken from the first
    ///   step. Whole fields are transposed into one curve per zone — the
    ///   zones of every step grouped by support and components, each curve
    ///   tabulated at the steps that carry it — their zones **shared**, not
    ///   copied. The abscissa is a float, or a tuple of floats
    ///   for a table of several variables (`((T, phi), value)`) — see
    ///   `SubEvolution`.
    /// - `out_of_range`: the policy of every curve built (default `"error"`),
    ///   the evolution keeping none of its own.
    /// - `abscissa_type`, `ordinate_type`: as for `SubEvolution`, set on every
    ///   curve; `None` names them `absc1`, … and `"value"`. An evolution read
    ///   by `step_by_step` as a function of time names its variable `"t"`.
    /// - `support`: a `FiniteElementSpace` — floats only. The law is placed
    ///   once on each of its subspaces, one curve per subspace: one law per
    ///   material when it is a model's `fespace()`.
    #[new]
    #[pyo3(signature = (steps, out_of_range=None, abscissa_type=None, ordinate_type=None, support=None))]
    fn py_new(
        py: Python<'_>,
        steps: Vec<(Py<PyAny>, Py<PyAny>)>,
        out_of_range: Option<OutOfRange>,
        abscissa_type: Option<Py<PyAny>>,
        ordinate_type: Option<String>,
        support: Option<PyRef<'_, PyFiniteElementSpace>>,
    ) -> PyResult<Self> {
        let oor = out_of_range.unwrap_or(OutOfRange::Error);
        if steps.is_empty() {
            return Err(PyValueError::new_err(
                "Evolution: at least one step is required",
            ));
        }
        let first = steps[0].1.bind(py);
        let abscissas: Vec<Vec<f64>> = steps
            .iter()
            .map(|(x, _)| extract_abscissa(x.bind(py)))
            .collect::<PyResult<_>>()?;

        let mut inner = if first.extract::<f64>().is_ok() {
            let mut pairs = Vec::with_capacity(steps.len());
            for (x, (_, v)) in abscissas.iter().zip(&steps) {
                pairs.push((x.clone(), v.bind(py).extract::<f64>()?));
            }
            Evolution::from_scalars(pairs, oor)?
        } else if first.extract::<PyRef<PyNodeField>>().is_ok() {
            let mut fields: Vec<PyRef<PyNodeField>> = Vec::with_capacity(steps.len());
            for (_, v) in &steps {
                fields.push(v.bind(py).extract::<PyRef<PyNodeField>>()?);
            }
            let refs: Vec<(Vec<f64>, &NodeField)> = abscissas
                .iter()
                .cloned()
                .zip(fields.iter().map(|f| &f.inner))
                .collect();
            Evolution::from_node_fields(&refs, oor)?
        } else if first.extract::<PyRef<PyElementField>>().is_ok() {
            let mut fields: Vec<PyRef<PyElementField>> = Vec::with_capacity(steps.len());
            for (_, v) in &steps {
                fields.push(v.bind(py).extract::<PyRef<PyElementField>>()?);
            }
            let refs: Vec<(Vec<f64>, &ElementField)> = abscissas
                .iter()
                .cloned()
                .zip(fields.iter().map(|f| &f.inner))
                .collect();
            Evolution::from_element_fields(&refs, oor)?
        } else {
            return Err(PyTypeError::new_err(
                "Evolution step value must be a float, a NodeField or an ElementField",
            ));
        };
        if let Some(t) = abscissa_type {
            inner.set_abscissa_types(extract_abscissa_types(t.bind(py))?)?;
        }
        if let Some(t) = ordinate_type {
            inner.set_ordinate_type(t)?;
        }
        if let Some(fes) = support {
            inner = inner.with_support(&fes.inner)?;
        }
        Ok(Self { inner })
    }

    /// The variable names of the first curve: a name for a curve, a tuple of
    /// names for a table (`None` only for an empty evolution). Each curve keeps
    /// its own — `E(T)` beside `sigma_y(T, phi)` — see
    /// `SubEvolution.abscissa_type`.
    fn abscissa_type(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        abscissa_types_to_py(py, &self.inner.abscissa_types())
    }

    /// What the first law gives; `None` for an evolution of fields.
    fn ordinate_type(&self) -> Option<String> {
        self.inner.ordinate_type()
    }

    /// A new evolution where every curve reading `old` reads `new`; the other
    /// curves are shared as they are, and this one keeps its names. Raises if
    /// no curve reads `old`, or one that does already reads `new`.
    fn rename_abscissa(&self, old: &str, new: &str) -> PyResult<Self> {
        Ok(Self {
            inner: self.inner.rename_abscissa(old, new)?,
        })
    }

    /// Every law at uniform values `x`: a `list[float]`, one per curve, in
    /// curve order. The supports play no part.
    ///
    /// `x` gives each variable its value, read by name: a list of
    /// `(name, value)` pairs (`[("T", 170.0), ("t", 2.0)]`), a float (the
    /// variable `absc1`) or a tuple of floats (`absc1`, `absc2`, …). Each
    /// curve reads its own variables and ignores the others; a variable a
    /// curve reads and `x` lacks raises. Out of range, each curve applies its
    /// own `out_of_range` policy; the `out_of_range` argument, when given,
    /// overrides them all for this query.
    #[pyo3(signature = (x, out_of_range=None))]
    fn interpolate_scalars(
        &self,
        py: Python<'_>,
        x: Py<PyAny>,
        out_of_range: Option<OutOfRange>,
    ) -> PyResult<Vec<f64>> {
        let values = extract_uniform(x.bind(py)).ok_or_else(|| {
            PyTypeError::new_err(format!("interpolate_scalars expects {UNIFORM_FORMS}"))
        })?;
        Ok(self
            .inner
            .interpolate_scalars(&as_named(&values), out_of_range)?)
    }

    /// A `NodeField`: every table of node fields at uniform values `x` (as for
    /// `interpolate_scalars`), one zone per curve; or the `NodeField` `x`
    /// mapped through every law like `cos` — each law reading its variables
    /// from the components named like them and writing one component, named
    /// after its ordinate, on the input's zones. A law with a support raises:
    /// it applies at Gauss points.
    #[pyo3(signature = (x, out_of_range=None))]
    fn interpolate_node_field(
        &self,
        py: Python<'_>,
        x: Py<PyAny>,
        out_of_range: Option<OutOfRange>,
    ) -> PyResult<PyNodeField> {
        let x = x.bind(py);
        let out = if let Ok(f) = x.extract::<PyRef<PyNodeField>>() {
            self.inner
                .interpolate_node_field(Input::Field(&f.inner), out_of_range)?
        } else {
            let values = extract_uniform(x).ok_or_else(|| {
                PyTypeError::new_err(format!(
                    "interpolate_node_field expects a NodeField, or {UNIFORM_FORMS}"
                ))
            })?;
            self.inner
                .interpolate_node_field(Input::Uniform(&as_named(&values)), out_of_range)?
        };
        Ok(PyNodeField { inner: out })
    }

    /// An `ElementField`, one zone per support carrying one component per
    /// curve that applies there:
    ///
    /// - tables of element fields at uniform values `x`: their values;
    /// - laws at uniform values `x`: a constant zone on each law's support
    ///   (a law without one raises);
    /// - laws at the `ElementField` `x`: on each input zone, the laws whose
    ///   support is that zone's, or that have none. A zone no law applies on
    ///   is left out; a law whose support no input zone lies on raises.
    ///
    /// Two laws giving one component on one support raise, as does a table of
    /// fields at a field.
    #[pyo3(signature = (x, out_of_range=None))]
    fn interpolate_element_field(
        &self,
        py: Python<'_>,
        x: Py<PyAny>,
        out_of_range: Option<OutOfRange>,
    ) -> PyResult<PyElementField> {
        let x = x.bind(py);
        let out = if let Ok(f) = x.extract::<PyRef<PyElementField>>() {
            self.inner
                .interpolate_element_field(Input::Field(&f.inner), out_of_range)?
        } else {
            let values = extract_uniform(x).ok_or_else(|| {
                PyTypeError::new_err(format!(
                    "interpolate_element_field expects an ElementField, or {UNIFORM_FORMS}"
                ))
            })?;
            self.inner
                .interpolate_element_field(Input::Uniform(&as_named(&values)), out_of_range)?
        };
        Ok(PyElementField { inner: out })
    }

    /// Plot the evolution. A **scalar** evolution draws an X-Y curve (one line
    /// per zone); a **field** evolution renders like `Mesh.plot(field=...)`
    /// with a frame slider (drag, or ← / →) picking the tabulated value.
    ///
    /// `save` writes a PNG/SVG (a single `frame`, default = last for fields);
    /// omit it for the interactive window. `mesh` supplies the surface for
    /// field evolutions (node frames default to a point cloud). `x_label` /
    /// `y_label` label the curve's axes, by default the variable's and the
    /// ordinate's names; `title` names the figure — above a curve, below a
    /// field frame (or as the window title), as for `Mesh.plot`.
    /// `revolve` / `revolve_angle` sweep an axisymmetric plot into its body
    /// of revolution — see `SubMesh.plot`.
    #[cfg(feature = "viz")]
    #[pyo3(signature = (view=None, save=None, show_axes=true, mesh=None, component=None, vmin=None, vmax=None, cmap=None, smooth=4, frame=None, revolve=false, revolve_angle=360.0, x_label=None, y_label=None, title=None))]
    #[allow(clippy::too_many_arguments)]
    fn plot(
        &self,
        view: Option<(f64, f64, f64)>,
        save: Option<std::path::PathBuf>,
        show_axes: bool,
        mesh: Option<PyRef<'_, PyMesh>>,
        component: Option<String>,
        vmin: Option<f64>,
        vmax: Option<f64>,
        cmap: Option<crate::viz::Colormap>,
        smooth: usize,
        frame: Option<usize>,
        revolve: bool,
        revolve_angle: f64,
        x_label: Option<String>,
        y_label: Option<String>,
        title: Option<String>,
    ) -> PyResult<()> {
        let view = crate::py::build_view(view, show_axes, revolve, revolve_angle)?;
        let scale = crate::viz::ColorScale {
            cmap: cmap.unwrap_or_default(),
            vmin,
            vmax,
        };
        self.inner.plot(
            view,
            save.as_deref(),
            mesh.as_ref().map(|m| &m.inner),
            component.as_deref(),
            scale,
            smooth,
            frame,
            x_label.as_deref(),
            y_label.as_deref(),
            title.as_deref(),
        )?;
        Ok(())
    }
}

crate::impl_aggregate_pymethods!(
    PyEvolution,
    PySubEvolution,
    "Evolution",
    sub_evolution,
    Evolution,
    r#"
class PyEvolution:
    @overload
    def __getitem__(self, key: int) -> pyo3_stub_gen.RustType["PySubEvolution"]:
        """`evolution[i]` → the `SubEvolution` of zone i: one tabulated curve,
        interpolated linearly against the variable."""
    @overload
    def __getitem__(self, key: slice) -> pyo3_stub_gen.RustType["PyEvolution"]:
        """`evolution[i:j:k]` → a fresh `Evolution` holding the sliced curves,
        shared with this one (no deep copy)."""
    def __or__(self, other: pyo3_stub_gen.RustType["PyEvolution"] | pyo3_stub_gen.RustType["PySubEvolution"]) -> pyo3_stub_gen.RustType["PyEvolution"]:
        """`evolution | other` → a fresh `Evolution` holding the curves of both,
        in first-seen order and deduplicated by object identity."""
    def __ror__(self, other: pyo3_stub_gen.RustType["PySubEvolution"]) -> pyo3_stub_gen.RustType["PyEvolution"]:
        """`sub_evolution | evolution` — the mirror of
        `evolution | sub_evolution`, differing only in that the lone curve
        comes first."""
    "#,
    r#"
class PySubEvolution:
    def __or__(self, other: pyo3_stub_gen.RustType["PySubEvolution"]) -> pyo3_stub_gen.RustType["PyEvolution"]:
        """`sub_evolution | sub_evolution` → a fresh `Evolution` holding both
        curves — the low-level way to build a multi-zone evolution."""
    "#
);
