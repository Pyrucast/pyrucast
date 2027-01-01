//! Python wrappers for [`crate::ops::export`] — write meshes and fields to
//! external file formats.

use crate::containers::mesh::Mesh;
use crate::py::element_field::PyElementField;
use crate::py::evolution::PyEvolution;
use crate::py::mesh::PyMesh;
use crate::py::node_field::PyNodeField;
use pyo3::exceptions::PyTypeError;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use std::path::Path;

/// Write `mesh`, and a field if given, to a legacy VTK file for ParaView.
///
/// The file is an `UNSTRUCTURED_GRID` that ParaView reads natively. Every
/// sub-mesh is written; a 2-D `Coords` is completed with `z = 0`.
///
/// # Parameters
///
/// - `mesh`: the mesh to write.
/// - `path`: the file to write. For an `Evolution`, the index of the series, a
///   `.vtk.series` file.
/// - `field`: what to write on the mesh:
///   - `None`: the geometry alone;
///   - a `NodeField`: `POINT_DATA`, one scalar array per component, the nodal
///     value at each point (`0` where the field defines nothing);
///   - an `ElementField`: `CELL_DATA`, one array per component, the mean of the
///     Gauss values of each cell. The field must come from a space built on
///     **this** mesh, so that its cells line up;
///   - an `Evolution` of node or element fields: a **time series**. Each
///     tabulated value goes to its own file next to `path`, `stem_0000.vtk`,
///     `stem_0001.vtk`, … — `stem` being the name of `path` up to its first
///     dot —, and ParaView opens the index as one dataset with a time slider.
/// - `binary`: `False` writes text; `True` writes raw big-endian numbers, much
///   smaller and faster to read for a large mesh.
///
/// # Raises
///
/// - `TypeError` if `field` is none of the types above.
/// - `RuntimeError` if a file cannot be written, or if a node field stands on
///   another `Coords` than the mesh — a node number only means something
///   inside one `Coords`.
#[cfg_attr(feature = "stub-gen", pyo3_stub_gen::derive::gen_stub_pyfunction)]
#[pyfunction]
#[pyo3(signature = (mesh, path, field=None, binary=false))]
pub fn export_vtk(
    mesh: PyRef<PyMesh>,
    path: &str,
    field: Option<&Bound<'_, PyAny>>,
    binary: bool,
) -> PyResult<()> {
    use crate::ops::export::VtkEncoding;
    let path = Path::new(path);
    let encoding = if binary {
        VtkEncoding::Binary
    } else {
        VtkEncoding::Ascii
    };
    match field {
        None => crate::ops::export::write_vtk_mesh(&mesh.inner, path, encoding)?,
        Some(obj) => {
            if let Ok(nf) = obj.extract::<PyRef<PyNodeField>>() {
                crate::ops::export::write_vtk_node_field(&mesh.inner, &nf.inner, path, encoding)?;
            } else if let Ok(ef) = obj.extract::<PyRef<PyElementField>>() {
                crate::ops::export::write_vtk_element_field(
                    &mesh.inner,
                    &ef.inner,
                    path,
                    encoding,
                )?;
            } else if let Ok(ev) = obj.extract::<PyRef<PyEvolution>>() {
                crate::ops::export::write_vtk_series(&mesh.inner, &ev.inner, path, encoding)?;
            } else {
                return Err(PyTypeError::new_err(
                    "field must be a NodeField, an ElementField or an Evolution",
                ));
            }
        }
    }
    Ok(())
}

/// Write meshes and fields to VTK XML multiblock files for ParaView.
///
/// Each mesh is a block: ParaView lists the meshes by name and shows, hides or
/// extracts each one. Several fields go into one file, and components named
/// like a vector or a tensor make one array, so that *Warp By Vector* deforms
/// the mesh by the displacement `u`. An `Evolution` makes a time series.
///
/// # Parameters
///
/// - `meshes`: a `dict` from block name to `Mesh`, all on one `Coords`; or a
///   `Mesh` alone, one block named after `path` up to its first dot. Each
///   block is a `.vtu` holding the cells of its mesh and the nodes they
///   reference; points are the active configuration of the `Coords`, a 2-D
///   one completed with `z = 0`.
/// - `fields`: a list of `NodeField`, `ElementField` and `Evolution`, `[]` for
///   the geometry alone. A zone lands on a sub-mesh when it stands on it: a
///   `NodeField` zone on the sub-mesh's POI1 companion, an `ElementField`
///   zone on a space built on the sub-mesh; it is skipped otherwise. An array
///   is present on a block when one of its sub-meshes carries it, and reads
///   `0` on the points or cells the others hold. An `ElementField` gives the
///   mean of each cell's Gauss values. An `Evolution` tabulates node or
///   element fields in time `t` (`abscissa_type="t"`), all evolutions at the
///   same times; a fixed field is written at every time.
/// - `path`: the file ParaView opens. Without evolution, the `.vtm`; the
///   `.vtu` go to the folder `stem/` next to it, `stem` being the name of
///   `path` up to its first dot. With an evolution, the `.vtm.series` index;
///   time `k` gets `stem/stem_000k.vtm` and its `stem/<mesh>_000k.vtu`. A
///   `.vtu` takes its mesh's name, each character outside `[A-Za-z0-9._-]`
///   turned to `_`.
/// - `binary`: `False` writes text; `True` appends raw little-endian numbers,
///   much smaller and faster to read for a large mesh.
///
/// Components are grouped by their names, cut at the last `_`: a base with at
/// least two components whose suffixes all fall in `x, y, z` makes a
/// 3-component vector (`u_x, u_y` give `u`, with `u_z = 0`), in
/// `xx, yy, zz, xy, yz, xz` a 6-component symmetric tensor in that order,
/// among the nine `xx … zz` a 9-component tensor row by row; missing
/// components read `0`. Every other component is an array of its own.
///
/// # Returns
///
/// The files written: the `.vtu`, then the `.vtm`, then the index of a series.
///
/// # Raises
///
/// - `TypeError` if `meshes` is neither a `Mesh` nor a `dict` of `Mesh`, or if
///   `fields` holds anything else than a `NodeField`, an `ElementField` or an
///   `Evolution`.
/// - `RuntimeError`, before any file is written, for an evolution of scalars,
///   in another variable than `t`, or at other times than another one; for a
///   component carried twice on one support; for meshes on different
///   `Coords`; for a node field on another `Coords` than the meshes'; for two
///   meshes writing one file. Also if a file cannot be written.
#[cfg_attr(feature = "stub-gen", pyo3_stub_gen::derive::gen_stub_pyfunction)]
#[pyfunction]
#[pyo3(signature = (meshes, fields, path, *, binary=false))]
pub fn export_vtm(
    meshes: &Bound<'_, PyAny>,
    fields: Vec<Bound<'_, PyAny>>,
    path: &str,
    binary: bool,
) -> PyResult<Vec<String>> {
    use crate::ops::export::vtm::{self, VtkField};
    use crate::ops::export::VtkEncoding;
    let path = Path::new(path);
    let named: Vec<(String, PyRef<'_, PyMesh>)> =
        if let Ok(mesh) = meshes.extract::<PyRef<PyMesh>>() {
            vec![(vtm::stem(path).to_string(), mesh)]
        } else if let Ok(dict) = meshes.cast::<PyDict>() {
            dict.iter()
                .map(|(k, v)| Ok((k.extract::<String>()?, v.extract::<PyRef<PyMesh>>()?)))
                .collect::<PyResult<_>>()?
        } else {
            return Err(PyTypeError::new_err(
                "meshes must be a Mesh or a dict of Mesh",
            ));
        };
    let groups: Vec<(String, &Mesh)> = named.iter().map(|(k, m)| (k.clone(), &m.inner)).collect();
    enum Held<'py> {
        Node(PyRef<'py, PyNodeField>),
        Element(PyRef<'py, PyElementField>),
        Evolution(PyRef<'py, PyEvolution>),
    }
    let held = fields
        .iter()
        .map(|f| {
            if let Ok(x) = f.extract::<PyRef<PyNodeField>>() {
                Ok(Held::Node(x))
            } else if let Ok(x) = f.extract::<PyRef<PyElementField>>() {
                Ok(Held::Element(x))
            } else if let Ok(x) = f.extract::<PyRef<PyEvolution>>() {
                Ok(Held::Evolution(x))
            } else {
                Err(PyTypeError::new_err(
                    "fields must hold NodeField, ElementField or Evolution",
                ))
            }
        })
        .collect::<PyResult<Vec<_>>>()?;
    let fields: Vec<VtkField<'_>> = held
        .iter()
        .map(|h| match h {
            Held::Node(x) => VtkField::Node(&x.inner),
            Held::Element(x) => VtkField::Element(&x.inner),
            Held::Evolution(x) => VtkField::Evolution(&x.inner),
        })
        .collect();
    let encoding = if binary {
        VtkEncoding::Binary
    } else {
        VtkEncoding::Ascii
    };
    let written = vtm::write(&groups, &fields, path, encoding)?;
    Ok(written
        .into_iter()
        .map(|p| p.to_string_lossy().into_owned())
        .collect())
}

/// Lay meshes and fields out as flat arrays, the shape `mesh.from_arrays` reads.
///
/// It is the one exit every exchange format goes through
/// (`pyrucast.export.to_gmsh`, `pyrucast.export.to_medcoupling`, the VTK
/// writer), and the mirror of `pyrucast.mesh.from_arrays`. The nodes are
/// numbered in the order they first appear; a cell present in several groups
/// is written once.
///
/// # Parameters
///
/// - `groups`: a `dict` from group name to `Mesh`, all on one `Coords`.
/// - `node_fields`: `NodeField`s, one row per exported node, `0` where a field
///   defines nothing.
/// - `element_fields`: `ElementField`s, on the cells their zones cover.
/// - `gauss`: `False` gives the Gauss **mean** per cell; `True` the raw values
///   per Gauss point, along with each type's rule.
/// - `order`: the node numbering inside a cell: `"pyrucast"` (the same as
///   VTK), `"gmsh"` or `"med"`.
/// - `first_tag`: the first node and cell tag (gmsh counts from 1,
///   medcoupling from 0).
///
/// # Returns
///
/// A `dict`:
///
/// - `"node_tags"`, `"node_coords"` (`dim` per node), `"dim"`;
/// - `"blocks"` — `(element_type, node_tags, cell_tags, groups)` per block of
///   cells sharing a type and a combination of groups; a cell of several
///   groups is exported once;
/// - `"node_fields"` — `(components, node_tags, values)`;
/// - `"cell_fields"` — `(components, cell_tags, values, layout)`, `layout`
///   being `"cell"` or the list of `(element_type, ref_nodes, xi, weights)`
///   rules, in pyrucast's reference element numbered in `order`.
///
/// Every array is an `Array`: read-only, and read **without a copy** by
/// `numpy.asarray` or `memoryview`.
///
/// # Raises
///
/// - `TypeError` if a value of `groups` is not a `Mesh`.
/// - `ValueError` if `order` is unknown.
/// - `RuntimeError` if the groups do not all lie on one `Coords`, or if a node
///   field stands on another `Coords` than the groups — a node number only
///   means something inside one `Coords`.
#[cfg_attr(feature = "stub-gen", pyo3_stub_gen::derive::gen_stub_pyfunction)]
#[pyfunction]
#[pyo3(signature = (groups, *, node_fields = Vec::new(), element_fields = Vec::new(), gauss = false, order = crate::ops::mesh::NodeOrder::Pyrucast, first_tag = 1))]
pub fn to_arrays<'py>(
    py: Python<'py>,
    groups: &Bound<'py, PyDict>,
    node_fields: Vec<Py<PyNodeField>>,
    element_fields: Vec<Py<PyElementField>>,
    gauss: bool,
    order: crate::ops::mesh::NodeOrder,
    first_tag: i64,
) -> PyResult<Bound<'py, PyDict>> {
    use crate::ops::export::arrays::{to_arrays, ElementLayout};
    use crate::py::arrays::PyArray;
    let named: Vec<(String, PyRef<'py, PyMesh>)> = groups
        .iter()
        .map(|(k, v)| Ok((k.extract::<String>()?, v.extract::<PyRef<'py, PyMesh>>()?)))
        .collect::<PyResult<_>>()?;
    let meshes: Vec<(String, &Mesh)> = named.iter().map(|(k, m)| (k.clone(), &m.inner)).collect();
    let nodes: Vec<PyRef<'py, PyNodeField>> =
        node_fields.iter().map(|f| f.bind(py).borrow()).collect();
    let elems: Vec<PyRef<'py, PyElementField>> =
        element_fields.iter().map(|f| f.bind(py).borrow()).collect();
    let layout = if gauss {
        ElementLayout::Gauss
    } else {
        ElementLayout::Cell
    };
    let node_refs: Vec<_> = nodes.iter().map(|f| &f.inner).collect();
    let elem_refs: Vec<_> = elems.iter().map(|f| (&f.inner, layout)).collect();
    let out = to_arrays(&meshes, &node_refs, &elem_refs, order, first_tag)?;

    let dict = PyDict::new(py);
    let node_tags = Py::new(py, PyArray::i64(out.node_tags))?;
    dict.set_item("node_tags", node_tags.clone_ref(py))?;
    dict.set_item("node_coords", PyArray::f64(out.node_coords))?;
    dict.set_item("dim", out.dim)?;
    let blocks = out
        .blocks
        .into_iter()
        .map(|b| {
            Ok((
                b.element_type.name(),
                Py::new(py, PyArray::i64(b.node_tags))?,
                Py::new(py, PyArray::i64(b.cell_tags))?,
                b.groups,
            ))
        })
        .collect::<PyResult<Vec<_>>>()?;
    dict.set_item("blocks", blocks)?;
    let node_out = out
        .node_fields
        .into_iter()
        .map(|f| {
            Ok((
                f.components,
                node_tags.clone_ref(py),
                Py::new(py, PyArray::f64(f.values))?,
            ))
        })
        .collect::<PyResult<Vec<_>>>()?;
    dict.set_item("node_fields", node_out)?;
    let cell_out = out
        .cell_fields
        .into_iter()
        .map(|f| {
            let layout: Bound<'py, PyAny> = if gauss {
                f.rules
                    .into_iter()
                    .map(|r| {
                        Ok((
                            r.element_type.name(),
                            Py::new(py, PyArray::f64(r.ref_nodes))?,
                            Py::new(py, PyArray::f64(r.xi))?,
                            Py::new(py, PyArray::f64(r.weights))?,
                        ))
                    })
                    .collect::<PyResult<Vec<_>>>()?
                    .into_pyobject(py)?
                    .into_any()
            } else {
                "cell".into_pyobject(py)?.into_any()
            };
            Ok((
                f.components,
                Py::new(py, PyArray::i64(f.cell_tags))?,
                Py::new(py, PyArray::f64(f.values))?,
                layout,
            ))
        })
        .collect::<PyResult<Vec<_>>>()?;
    dict.set_item("cell_fields", cell_out)?;
    Ok(dict)
}
