//! Export meshes and fields to **VTK XML multiblock** files for ParaView: one
//! `.vtu` (unstructured grid) per named mesh, gathered by a `.vtm`, or a time
//! series of them indexed by a `.vtm.series` file.
//!
//! [`write()`] lays each mesh out through [`to_arrays`], the exit every
//! exchange format shares, and writes:
//!
//! - **one block per named mesh**: ParaView lists the meshes by name and
//!   shows, hides or extracts each one;
//! - **the fields standing on that mesh**: a zone lands on a submesh when it
//!   stands on it — a node-field zone on the submesh's POI1 companion, an
//!   element-field zone on a space built on the submesh — and is skipped
//!   otherwise. An array is present on a block when one of its submeshes
//!   carries it, and reads `0` on the points or cells the others hold;
//! - **vectors and tensors read from the component names**: `u_x, u_y` make
//!   the 3-component vector `u`, which ParaView's *Warp By Vector* deforms the
//!   mesh by; `sigma_xx … sigma_xy` a 6-component symmetric tensor;
//! - **a time series** when a field is an [`Evolution`] in time `t`: one
//!   `.vtm` per time, each pointing at that time's `.vtu` files, and the
//!   `.vtm.series` index ParaView opens as one dataset with a time slider.
//!
//! Points are the active configuration of the `Coords`, padded to 3-D with
//! `z = 0`; an element field gives the mean of each cell's Gauss values. Cell
//! types and node orders are those of the legacy writer
//! ([`crate::ops::export::vtk`]).

use crate::aggregate::Aggregate;
use crate::containers::element_field::ElementField;
use crate::containers::evolution::{Evolution, ValueKind};
use crate::containers::field::SubField;
use crate::containers::mesh::{Mesh, SubMesh};
use crate::containers::node_field::NodeField;
use crate::error::{PyrucastError, Result};
use crate::handle::Handle;
use crate::ops::export::arrays::{
    to_arrays, ElementLayout, Exported, ExportedCellField, ExportedNodeField,
};
use crate::ops::export::vtk::VtkEncoding;
use crate::ops::mesh::arrays::NodeOrder;
use crate::parallel::*;
use std::fmt::Write as _;
use std::fs::File;
use std::io::{BufWriter, Write as _};
use std::path::{Path, PathBuf};

/// The name of time in an evolution — the variable `step_by_step` reads its
/// curves at. A series is an evolution in `t` alone.
const TIME: &str = "t";

/// The suffixes of a vector, in VTK's order.
const VECTOR: [&str; 3] = ["x", "y", "z"];
/// The suffixes of a symmetric tensor, in ParaView's order.
const SYMMETRIC: [&str; 6] = ["xx", "yy", "zz", "xy", "yz", "xz"];
/// The suffixes of a full tensor, row by row.
const FULL: [&str; 9] = ["xx", "xy", "xz", "yx", "yy", "yz", "zx", "zy", "zz"];

/// What [`write()`] puts on the meshes.
///
/// ```
/// # use pyrucast::atoms::Node;
/// # use pyrucast::containers::node_field::NodeField;
/// # use pyrucast::coords::Coords;
/// # use pyrucast::handle::Handle;
/// # use pyrucast::ops::{export::vtm::VtkField, mesh};
/// # let coords = Handle::new(Coords::new(2)?);
/// # let n: Vec<Node> = [[0.0, 0.0], [1.0, 0.0]]
/// #     .iter().map(|p| Node::create_in(coords.clone(), p).unwrap()).collect();
/// # let support = mesh::poi1_from_nodes(&n)?;
/// let t = NodeField::new(&support, vec!["T".into()])?;
/// // One list mixes node fields, element fields and evolutions.
/// let fields = [VtkField::Node(&t)];
/// assert!(matches!(fields[0], VtkField::Node(_)));
/// # Ok::<(), pyrucast::PyrucastError>(())
/// ```
pub enum VtkField<'a> {
    /// A node field: `PointData`.
    Node(&'a NodeField),
    /// An element field: `CellData`, the mean of each cell's Gauss values.
    Element(&'a ElementField),
    /// An evolution of node or element fields in time `t`: one field per time
    /// of the series.
    Evolution(&'a Evolution),
}

/// One data array of a `.vtu`: its name and, per VTK component, the name it
/// stands for and the field column it reads (`None`: a zero).
struct VtkArray {
    name: String,
    components: Vec<(String, Option<usize>)>,
}

/// The data arrays a list of components makes. Each name is cut at its last
/// `_` into a base and a suffix. A base with at least two components whose
/// suffixes all fall in one of [`VECTOR`], [`SYMMETRIC`] or [`FULL`] makes one
/// array of that layout, its missing components reading zero, placed where its
/// first component stands; every other component is an array of its own. A
/// base that is itself a component name stays apart.
fn vtk_arrays(components: &[String]) -> Vec<VtkArray> {
    let split: Vec<Option<(&str, &str)>> = components
        .iter()
        .map(|name| {
            name.rsplit_once('_')
                .filter(|(base, suffix)| !base.is_empty() && !suffix.is_empty())
        })
        .collect();
    let mut taken = vec![false; components.len()];
    let mut arrays = Vec::new();
    for (column, name) in components.iter().enumerate() {
        if taken[column] {
            continue;
        }
        // The components sharing this one's base, and the layout they fill.
        let grouped = split[column].and_then(|(base, _)| {
            if components.iter().any(|other| other == base) {
                return None;
            }
            let members: Vec<(&str, usize)> = split
                .iter()
                .enumerate()
                .filter_map(|(c, s)| s.filter(|(b, _)| *b == base).map(|(_, suffix)| (suffix, c)))
                .collect();
            if members.len() < 2 {
                return None;
            }
            let fills = |slots: &'static [&'static str]| {
                members
                    .iter()
                    .all(|(suffix, _)| slots.contains(suffix))
                    .then_some(slots)
            };
            let slots = fills(&VECTOR)
                .or_else(|| fills(&SYMMETRIC))
                .or_else(|| fills(&FULL))?;
            Some((base, slots, members))
        });
        match grouped {
            Some((base, slots, members)) => {
                for &(_, c) in &members {
                    taken[c] = true;
                }
                arrays.push(VtkArray {
                    name: base.to_string(),
                    components: slots
                        .iter()
                        .map(|slot| {
                            let read = members.iter().find(|(s, _)| s == slot).map(|&(_, c)| c);
                            (format!("{base}_{slot}"), read)
                        })
                        .collect(),
                });
            }
            None => arrays.push(VtkArray {
                name: name.clone(),
                components: vec![(name.clone(), Some(column))],
            }),
        }
    }
    arrays
}

/// A number type a VTK data array holds.
trait Number: Copy + Send + Sync {
    /// Its little-endian bytes, appended to `out`.
    fn put(self, out: &mut Vec<u8>);
    /// Its text, appended to `out`.
    fn text(self, out: &mut String);
}

impl Number for f64 {
    fn put(self, out: &mut Vec<u8>) {
        out.extend_from_slice(&self.to_le_bytes());
    }
    /// The shortest text that reads back the same number, in exponent form
    /// when it is very large or very small.
    fn text(self, out: &mut String) {
        let _ = write!(out, "{self:?}");
    }
}

impl Number for i64 {
    fn put(self, out: &mut Vec<u8>) {
        out.extend_from_slice(&self.to_le_bytes());
    }
    fn text(self, out: &mut String) {
        let _ = write!(out, "{self}");
    }
}

impl Number for u8 {
    fn put(self, out: &mut Vec<u8>) {
        out.push(self);
    }
    fn text(self, out: &mut String) {
        let _ = write!(out, "{self}");
    }
}

/// Append `rows` × `width` numbers, `value(row, j)`: one row per line in
/// ASCII (formatted in parallel, a chunk of rows per job, appended in order),
/// raw little-endian in binary. The byte count of a binary array is the
/// caller's.
fn put_rows<T: Number>(
    out: &mut Vec<u8>,
    encoding: VtkEncoding,
    rows: usize,
    width: usize,
    value: impl Fn(usize, usize) -> T + Sync,
) {
    match encoding {
        VtkEncoding::Ascii => {
            let chunks: Vec<String> = (0..rows.div_ceil(MIN_PARALLEL_LEN))
                .into_par_iter()
                .map(|chunk| {
                    let mut text = String::new();
                    let first = chunk * MIN_PARALLEL_LEN;
                    for r in first..rows.min(first + MIN_PARALLEL_LEN) {
                        for j in 0..width {
                            if j > 0 {
                                text.push(' ');
                            }
                            value(r, j).text(&mut text);
                        }
                        text.push('\n');
                    }
                    text
                })
                .collect();
            for text in &chunks {
                out.extend_from_slice(text.as_bytes());
            }
        }
        VtkEncoding::Binary => {
            out.reserve(rows * width * std::mem::size_of::<T>());
            for r in 0..rows {
                for j in 0..width {
                    value(r, j).put(out);
                }
            }
        }
    }
}

/// `s` fit for an XML attribute value.
fn escape(s: &str) -> String {
    s.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
}

/// The `<Points>` and `<Cells>` of one block, encoded once and written at
/// every time.
struct Geometry {
    n_points: usize,
    n_cells: usize,
    /// The `<Points>` and `<Cells>` elements.
    xml: Vec<u8>,
    /// In binary, the arrays these elements point at, from offset 0 of the
    /// appended data.
    raw: Vec<u8>,
}

impl Geometry {
    fn of(arrays: &Exported, encoding: VtkEncoding) -> Self {
        let n_points = arrays.node_tags.len();
        let n_cells = arrays.blocks.iter().map(|b| b.cell_tags.len()).sum();
        let mut g = Self {
            n_points,
            n_cells,
            xml: Vec::new(),
            raw: Vec::new(),
        };
        let (dim, d) = (arrays.dim, arrays.dim.min(3));

        let mut body = Vec::new();
        put_rows(&mut body, encoding, n_points, 3, |r, j| {
            if j < d {
                arrays.node_coords[r * dim + j]
            } else {
                0.0
            }
        });
        g.xml.extend_from_slice(b"<Points>\n");
        g.put(
            encoding,
            "type=\"Float64\" Name=\"Points\" NumberOfComponents=\"3\"",
            body,
        );
        g.xml.extend_from_slice(b"</Points>\n<Cells>\n");

        let mut body = Vec::new();
        for b in &arrays.blocks {
            let npc = b.element_type.nodes_per_cell();
            put_rows(&mut body, encoding, b.cell_tags.len(), npc, |r, j| {
                b.node_tags[r * npc + j]
            });
        }
        g.put(encoding, "type=\"Int64\" Name=\"connectivity\"", body);

        let mut ends = Vec::with_capacity(n_cells);
        let mut end = 0_i64;
        for b in &arrays.blocks {
            let npc = i64::try_from(b.element_type.nodes_per_cell())
                .expect("a cell holds a few dozen nodes at most");
            for _ in &b.cell_tags {
                end += npc;
                ends.push(end);
            }
        }
        let mut body = Vec::new();
        put_rows(&mut body, encoding, n_cells, 1, |r, _| ends[r]);
        g.put(encoding, "type=\"Int64\" Name=\"offsets\"", body);

        let mut body = Vec::new();
        for b in &arrays.blocks {
            let code = b.element_type.as_kind().vtk_code();
            put_rows(&mut body, encoding, b.cell_tags.len(), 1, |_, _| code);
        }
        g.put(encoding, "type=\"UInt8\" Name=\"types\"", body);
        g.xml.extend_from_slice(b"</Cells>\n");
        g
    }

    /// One `<DataArray>`: its numbers inline in ASCII, or in `raw` behind
    /// their byte count in binary.
    fn put(&mut self, encoding: VtkEncoding, attributes: &str, body: Vec<u8>) {
        match encoding {
            VtkEncoding::Ascii => {
                let open = format!("<DataArray {attributes} format=\"ascii\">\n");
                self.xml.extend_from_slice(open.as_bytes());
                self.xml.extend_from_slice(&body);
                self.xml.extend_from_slice(b"</DataArray>\n");
            }
            VtkEncoding::Binary => {
                let tag = format!(
                    "<DataArray {attributes} format=\"appended\" offset=\"{}\"/>\n",
                    self.raw.len()
                );
                self.xml.extend_from_slice(tag.as_bytes());
                let count = u64::try_from(body.len()).expect("a byte count fits in 64 bits");
                self.raw.extend_from_slice(&count.to_le_bytes());
                self.raw.extend_from_slice(&body);
            }
        }
    }
}

/// The signature of a field's values: `value(row, column)`.
type Values<'a> = &'a (dyn Fn(usize, usize) -> f64 + Sync);

/// Write one `.vtu`: the geometry, plus a node field's values on its points
/// and an element field's on its cells (`0` on the cells it does not cover).
/// Streamed through a buffer: one array's numbers in memory at a time.
fn write_vtu(
    target: &Path,
    geometry: &Geometry,
    encoding: VtkEncoding,
    nodes: &ExportedNodeField,
    cells: &ExportedCellField,
) -> Result<()> {
    let (pw, cw) = (nodes.components.len(), cells.components.len());
    let mut row_of = vec![None; geometry.n_cells];
    for (k, &tag) in cells.cell_tags.iter().enumerate() {
        row_of[usize::try_from(tag).expect("the cell tags count from 0")] = Some(k);
    }
    let point_value = |r: usize, c: usize| nodes.values[r * pw + c];
    let cell_value = |r: usize, c: usize| row_of[r].map_or(0.0, |k| cells.values[k * cw + c]);
    let sections: [(&str, Vec<VtkArray>, usize, Values<'_>); 2] = [
        (
            "PointData",
            vtk_arrays(&nodes.components),
            geometry.n_points,
            &point_value,
        ),
        (
            "CellData",
            vtk_arrays(&cells.components),
            geometry.n_cells,
            &cell_value,
        ),
    ];
    // An array's numbers: per VTK component, the field column it reads, or a
    // zero.
    let fill = |body: &mut Vec<u8>, array: &VtkArray, rows: usize, value: Values<'_>| {
        body.clear();
        put_rows(body, encoding, rows, array.components.len(), |r, j| {
            array.components[j].1.map_or(0.0, |c| value(r, c))
        });
    };

    let mut out = BufWriter::new(File::create(target)?);
    write!(
        out,
        "<?xml version=\"1.0\"?>\n\
         <VTKFile type=\"UnstructuredGrid\" version=\"1.0\" byte_order=\"LittleEndian\" \
         header_type=\"UInt64\">\n<UnstructuredGrid>\n\
         <Piece NumberOfPoints=\"{}\" NumberOfCells=\"{}\">\n",
        geometry.n_points, geometry.n_cells
    )?;
    let mut body = Vec::new();
    // In binary, the field arrays follow the geometry in the appended data.
    let mut offset = geometry.raw.len();
    for (section, arrays, rows, value) in &sections {
        writeln!(out, "<{section}>")?;
        for array in arrays {
            let width = array.components.len();
            let mut tag = format!(
                "<DataArray type=\"Float64\" Name=\"{}\" NumberOfComponents=\"{width}\"",
                escape(&array.name.replace(char::is_whitespace, "_"))
            );
            if width > 1 {
                for (j, (name, _)) in array.components.iter().enumerate() {
                    let _ = write!(tag, " ComponentName{j}=\"{}\"", escape(name));
                }
            }
            match encoding {
                VtkEncoding::Ascii => {
                    writeln!(out, "{tag} format=\"ascii\">")?;
                    fill(&mut body, array, *rows, *value);
                    out.write_all(&body)?;
                    out.write_all(b"</DataArray>\n")?;
                }
                VtkEncoding::Binary => {
                    writeln!(out, "{tag} format=\"appended\" offset=\"{offset}\"/>")?;
                    offset += 8 + 8 * rows * width;
                }
            }
        }
        writeln!(out, "</{section}>")?;
    }
    out.write_all(&geometry.xml)?;
    out.write_all(b"</Piece>\n</UnstructuredGrid>\n")?;
    if encoding == VtkEncoding::Binary {
        out.write_all(b"<AppendedData encoding=\"raw\">\n_")?;
        out.write_all(&geometry.raw)?;
        for (_, arrays, rows, value) in &sections {
            for array in arrays {
                fill(&mut body, array, *rows, *value);
                let count = u64::try_from(body.len()).expect("a byte count fits in 64 bits");
                out.write_all(&count.to_le_bytes())?;
                out.write_all(&body)?;
            }
        }
        out.write_all(b"\n</AppendedData>\n")?;
    }
    out.write_all(b"</VTKFile>\n")?;
    out.flush()?;
    Ok(())
}

/// The `.vtm` gathering `blocks`: (block name, `.vtu` path relative to the
/// `.vtm`).
fn vtm_text(blocks: &[(&str, String)]) -> String {
    let mut s = String::from(
        "<?xml version=\"1.0\"?>\n<VTKFile type=\"vtkMultiBlockDataSet\" version=\"1.0\" \
         byte_order=\"LittleEndian\" header_type=\"UInt64\">\n<vtkMultiBlockDataSet>\n",
    );
    for (i, (name, file)) in blocks.iter().enumerate() {
        let _ = writeln!(
            s,
            "<DataSet index=\"{i}\" name=\"{}\" file=\"{}\"/>",
            escape(name),
            escape(file)
        );
    }
    s.push_str("</vtkMultiBlockDataSet>\n</VTKFile>\n");
    s
}

/// The name of `path` up to its first dot: what names the folder of the
/// `.vtu` files, the `.vtm` of a series and the block of a lone mesh
/// (`out/chauffe.vtm.series` → `chauffe`).
pub(crate) fn stem(path: &Path) -> &str {
    let file = path
        .file_name()
        .and_then(|f| f.to_str())
        .unwrap_or("export");
    file.split_once('.').map_or(file, |(s, _)| s)
}

/// Write meshes and fields to **VTK XML multiblock** files for ParaView.
///
/// - **Blocks.** Each `(name, mesh)` of `groups` is a block: a `.vtu` holding
///   the cells of `mesh` and the nodes they reference, named `name` in the
///   `.vtm`. All meshes lie on one `Coords`; points are its active
///   configuration, padded to 3-D with `z = 0`.
/// - **Fields.** A zone lands on a submesh of a mesh when it stands on it: a
///   node-field zone on the submesh's POI1 companion, an element-field zone
///   on a space built on the submesh; it is skipped otherwise. An array is
///   present on a block when one of its submeshes carries it, and reads `0`
///   on the points or cells the others hold. An element field gives the mean
///   of each cell's Gauss values. One component carried twice on one support
///   is refused; on two supports, both fill the same array.
/// - **Arrays.** Components are grouped by their names: cut at the last `_`,
///   a base with at least two components whose suffixes all fall in
///   `{x, y, z}` makes a 3-component vector (`u_x, u_y` → `u`, `u_z = 0`), in
///   `{xx, yy, zz, xy, yz, xz}` a 6-component symmetric tensor in that order,
///   among the nine `xx … zz` a 9-component tensor row by row — missing
///   components read `0`. Every other component is an array of its own.
/// - **Files.** Without evolution, `path` is the `.vtm`, and the `.vtu` go to
///   the folder `stem/` next to it, `stem` being the name of `path` up to its
///   first dot. With an evolution, `path` is the `.vtm.series` index; each
///   time `k` gets `stem/stem_000k.vtm` and its `stem/<mesh>_000k.vtu`. A
///   `.vtu` takes the mesh's name, each character outside `[A-Za-z0-9._-]`
///   turned to `_`.
/// - **Time.** Every evolution tabulates node or element fields in time `t`
///   alone, all at the same times; a fixed field is written at every time.
///
/// Everything refused is refused before the first file is written: an
/// evolution of scalars, in another variable than `t`, or at other times
/// than another one; a component carried twice on one support; meshes on
/// different `Coords`; a node field — or an evolution of node fields — on
/// another `Coords` than the meshes'; two meshes writing one file. Returns
/// the files written: the `.vtu`, then the `.vtm`, then the index of a series.
///
/// ```
/// # use pyrucast::aggregate::Aggregate;
/// # use pyrucast::atoms::{ElementType, Node};
/// # use pyrucast::containers::element_field::ElementField;
/// # use pyrucast::containers::finite_element_space::FiniteElementSpace;
/// # use pyrucast::containers::mesh::{Mesh, SubMesh};
/// # use pyrucast::containers::node_field::NodeField;
/// # use pyrucast::coords::Coords;
/// # use pyrucast::handle::Handle;
/// # use pyrucast::ops::export::{vtm::{self, VtkField}, VtkEncoding};
/// # let coords = Handle::new(Coords::new(2)?);
/// # let n: Vec<Node> = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]
/// #     .iter().map(|p| Node::create_in(coords.clone(), p).unwrap()).collect();
/// # let mut tri = SubMesh::new(coords.clone(), ElementType::TRI3);
/// # tri.add_cell(&[n[0].id(), n[1].id(), n[2].id()])?;
/// # tri.add_cell(&[n[0].id(), n[2].id(), n[3].id()])?;
/// # let mut seg = SubMesh::new(coords.clone(), ElementType::SEG2);
/// # seg.add_cell(&[n[0].id(), n[1].id()])?;
/// let plaque = Mesh::from_submesh(tri);
/// let bas = Mesh::from_submesh(seg);
/// // A displacement on the plate's nodes, a stress on its cells.
/// let u = NodeField::new(&plaque, vec!["u_x".into(), "u_y".into()])?;
/// let fes = FiniteElementSpace::lagrange1(&plaque)?;
/// let sigma = ElementField::new(
///     &fes,
///     ["sigma_xx", "sigma_yy", "sigma_zz", "sigma_xy"].map(String::from).to_vec(),
/// )?;
/// # let dir = std::env::temp_dir().join(format!("pyrucast_vtm_doc_{}", std::process::id()));
/// # std::fs::create_dir_all(&dir)?;
/// let written = vtm::write(
///     &[("plaque".into(), &plaque), ("bas".into(), &bas)],
///     &[VtkField::Node(&u), VtkField::Element(&sigma)],
///     &dir.join("essai.vtm"),
///     VtkEncoding::Ascii,
/// )?;
/// // One .vtu per mesh, then the .vtm ParaView opens.
/// assert_eq!(
///     written,
///     [dir.join("essai/plaque.vtu"), dir.join("essai/bas.vtu"), dir.join("essai.vtm")]
/// );
/// let plate = std::fs::read_to_string(&written[0])?;
/// assert!(plate.contains(r#"Name="u" NumberOfComponents="3""#)); // a vector
/// assert!(plate.contains(r#"Name="sigma" NumberOfComponents="6""#)); // a tensor
/// // The bottom edge carries neither: no zone stands on its submesh.
/// assert!(!std::fs::read_to_string(&written[1])?.contains(r#"Name="u""#));
/// // A node field on another `Coords` shares the nodes' numbers, not the
/// // nodes: refused before the first file.
/// # let other = Handle::new(Coords::new(2).unwrap());
/// # let n_b: Vec<Node> = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]
/// #     .iter().map(|p| Node::create_in(other.clone(), p).unwrap()).collect();
/// # let mut tri_b = SubMesh::new(other, ElementType::TRI3);
/// # tri_b.add_cell(&[n_b[0].id(), n_b[1].id(), n_b[2].id()])?;
/// # tri_b.add_cell(&[n_b[0].id(), n_b[2].id(), n_b[3].id()])?;
/// # let plaque_b = Mesh::from_submesh(tri_b);
/// # let u_b = NodeField::new(&plaque_b, vec!["u_x".into(), "u_y".into()])?;
/// assert!(vtm::write(
///     &[("plaque".into(), &plaque)],
///     &[VtkField::Node(&u_b)],
///     &dir.join("refused.vtm"),
///     VtkEncoding::Ascii
/// )
/// .is_err());
/// # std::fs::remove_dir_all(&dir)?;
/// # Ok::<(), pyrucast::PyrucastError>(())
/// ```
pub fn write(
    groups: &[(String, &Mesh)],
    fields: &[VtkField<'_>],
    path: &Path,
    encoding: VtkEncoding,
) -> Result<Vec<PathBuf>> {
    // ── Every refusal before the first file ─────────────────────────────────
    // The times of the series: empty without evolution, an evolution holding
    // one time at least.
    let mut times: Vec<f64> = Vec::new();
    for field in fields {
        let VtkField::Evolution(e) = field else {
            continue;
        };
        if e.kind()? == ValueKind::Scalar {
            return Err(PyrucastError::Message(
                "export_vtm: an evolution of scalars has no place in a VTK file — pass an \
                 evolution of node or element fields"
                    .into(),
            ));
        }
        for sub in e.iter() {
            let sub = sub.read();
            if *sub.abscissa_types() != [TIME] {
                return Err(PyrucastError::Message(format!(
                    "export_vtm: a series is an evolution in time `{TIME}` alone, not in {:?} — \
                     build it with abscissa_type=\"{TIME}\"",
                    sub.abscissa_types()
                )));
            }
        }
        let at = e.shared_abscissas()?;
        if times.is_empty() {
            times = at;
        } else if times != at {
            return Err(PyrucastError::Message(
                "export_vtm: the evolutions of one series must share their times".into(),
            ));
        }
    }
    let coords = groups
        .iter()
        .filter(|(_, mesh)| !mesh.is_empty())
        .map(|(_, mesh)| mesh.coords())
        .collect::<Result<Vec<_>>>()?;
    for pair in coords.windows(2) {
        crate::coords::ensure_same_coords(&pair[0], &pair[1])?;
    }
    // A node field is written through the meshes' node table: it must stand on
    // their Coords, or its values land on other nodes — or nowhere. The check
    // above puts all the meshes on one Coords; an all-empty group set has
    // none, and writes no node data either way.
    if let Some(coords) = coords.first() {
        for field in fields {
            match field {
                VtkField::Node(f) => crate::coords::ensure_field_on_coords(f, coords)?,
                VtkField::Element(_) => {}
                VtkField::Evolution(e) => {
                    if e.kind()? == ValueKind::Node {
                        // The frames of a zone share one support
                        // (`check_same_layout`): frame 0 carries the Coords
                        // of all of them.
                        crate::coords::ensure_field_on_coords(&e.node_frame(0)?, coords)?;
                    }
                }
            }
        }
    }
    // Each mesh's `.vtu` takes its name, every character outside
    // `[A-Za-z0-9._-]` turned to `_`.
    let files: Vec<String> = groups
        .iter()
        .map(|(name, _)| {
            name.chars()
                .map(|c| {
                    if c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-') {
                        c
                    } else {
                        '_'
                    }
                })
                .collect()
        })
        .collect();
    for (i, file) in files.iter().enumerate() {
        if let Some(j) = files[..i].iter().position(|f| f == file) {
            return Err(PyrucastError::Message(format!(
                "export_vtm: the meshes {:?} and {:?} would both write {file}.vtu — rename one",
                groups[j].0, groups[i].0
            )));
        }
    }

    // ── The zones of every field at each time ───────────────────────────────
    // A fixed field's zones at every time, an evolution's frame `k` at time
    // `k`. Zones are shared, not copied.
    let steps = times.len().max(1);
    let mut zones = Vec::with_capacity(steps);
    for k in 0..steps {
        let (mut on_nodes, mut on_cells) = (Vec::new(), Vec::new());
        for field in fields {
            match field {
                VtkField::Node(f) => on_nodes.extend(f.iter().cloned()),
                VtkField::Element(f) => on_cells.extend(f.iter().cloned()),
                VtkField::Evolution(e) => {
                    if e.kind()? == ValueKind::Element {
                        on_cells.extend(e.element_frame(k)?.iter().cloned());
                    } else {
                        on_nodes.extend(e.node_frame(k)?.iter().cloned());
                    }
                }
            }
        }
        zones.push((on_nodes, on_cells));
    }

    // ── The zones standing on each mesh, at each time ───────────────────────
    // A node zone stands on a submesh's POI1 companion, an element zone on a
    // space built on the submesh. The companions are fetched before any
    // `Coords` guard is taken: building one writes it. One component carried
    // twice on one support is refused — by `add_sub` on one POI1 or one space,
    // here for two spaces of one submesh.
    let mut landed = Vec::with_capacity(groups.len());
    for (_, mesh) in groups {
        let submeshes: Vec<Handle<SubMesh>> = mesh.iter().cloned().collect();
        let companions: Vec<Handle<SubMesh>> = submeshes.iter().map(SubMesh::to_poi1).collect();
        let mut at_times = Vec::with_capacity(steps);
        for (on_nodes, on_cells) in &zones {
            let mut nodes = NodeField::default();
            for zone in on_nodes {
                let support = zone.read().support();
                if companions.iter().any(|c| c.same_object(&support)) {
                    nodes.add_sub(zone.clone())?;
                }
            }
            let mut cells = ElementField::default();
            let mut carried: Vec<Vec<String>> = vec![Vec::new(); submeshes.len()];
            for zone in on_cells {
                let z = zone.read();
                let submesh = z.support().read().submesh();
                let Some(s) = submeshes.iter().position(|m| m.same_object(&submesh)) else {
                    continue;
                };
                for component in z.components() {
                    if carried[s].contains(component) {
                        return Err(PyrucastError::Message(format!(
                            "export_vtm: component {component} is carried twice on one \
                             submesh, by two element fields or two spaces of one"
                        )));
                    }
                    carried[s].push(component.clone());
                }
                drop(z);
                cells.add_sub(zone.clone())?;
            }
            at_times.push((nodes, cells));
        }
        landed.push(at_times);
    }

    // ── The .vtu, mesh by mesh ──────────────────────────────────────────────
    let stem = stem(path);
    let folder = path.parent().unwrap_or(Path::new("")).join(stem);
    std::fs::create_dir_all(&folder)?;
    let in_time = !times.is_empty();
    let vtu = |file: &str, k: usize| {
        if in_time {
            format!("{file}_{k:04}.vtu")
        } else {
            format!("{file}.vtu")
        }
    };
    let mut written = Vec::new();
    for (((name, mesh), file), at_times) in groups.iter().zip(&files).zip(&landed) {
        let nodes: Vec<&NodeField> = at_times.iter().map(|(n, _)| n).collect();
        let cells: Vec<(&ElementField, ElementLayout)> = at_times
            .iter()
            .map(|(_, c)| (c, ElementLayout::Cell))
            .collect();
        let arrays = to_arrays(
            &[(name.clone(), *mesh)],
            &nodes,
            &cells,
            NodeOrder::Pyrucast,
            0,
        )?;
        let geometry = Geometry::of(&arrays, encoding);
        for k in 0..steps {
            let target = folder.join(vtu(file, k));
            write_vtu(
                &target,
                &geometry,
                encoding,
                &arrays.node_fields[k],
                &arrays.cell_fields[k],
            )?;
            written.push(target);
        }
    }

    // ── The .vtm, and the index of a series ─────────────────────────────────
    if !in_time {
        let blocks: Vec<(&str, String)> = groups
            .iter()
            .zip(&files)
            .map(|((name, _), file)| (name.as_str(), format!("{stem}/{}", vtu(file, 0))))
            .collect();
        std::fs::write(path, vtm_text(&blocks))?;
        written.push(path.to_path_buf());
        return Ok(written);
    }
    let mut index = String::from("{\n  \"file-series-version\": \"1.0\",\n  \"files\": [\n");
    for (k, t) in times.iter().enumerate() {
        let name = format!("{stem}_{k:04}.vtm");
        let blocks: Vec<(&str, String)> = groups
            .iter()
            .zip(&files)
            .map(|((block, _), file)| (block.as_str(), vtu(file, k)))
            .collect();
        let target = folder.join(&name);
        std::fs::write(&target, vtm_text(&blocks))?;
        written.push(target);
        // The entry as a JSON string.
        let entry = format!("{stem}/{name}")
            .replace('\\', "\\\\")
            .replace('"', "\\\"");
        let sep = if k + 1 < times.len() { "," } else { "" };
        let _ = writeln!(
            index,
            "    {{ \"name\": \"{entry}\", \"time\": {t:?} }}{sep}"
        );
    }
    index.push_str("  ]\n}\n");
    std::fs::write(path, index)?;
    written.push(path.to_path_buf());
    Ok(written)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::atoms::{ElementType, Node};
    use crate::containers::evolution::OutOfRange;
    use crate::containers::finite_element_space::FiniteElementSpace;
    use crate::coords::Coords;

    fn names(list: &[&str]) -> Vec<String> {
        list.iter().map(|s| s.to_string()).collect()
    }

    /// A unit square of two TRI3 (`plaque`) and its bottom SEG2 (`bas`), plus
    /// the four nodes.
    fn plate() -> (Mesh, Mesh, Vec<Node>) {
        let coords = Handle::new(Coords::new(2).unwrap());
        let n: Vec<Node> = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]
            .iter()
            .map(|p| Node::create_in(coords.clone(), p).unwrap())
            .collect();
        let mut tri = SubMesh::new(coords.clone(), ElementType::TRI3);
        tri.add_cell(&[n[0].id(), n[1].id(), n[2].id()]).unwrap();
        tri.add_cell(&[n[0].id(), n[2].id(), n[3].id()]).unwrap();
        let mut seg = SubMesh::new(coords, ElementType::SEG2);
        seg.add_cell(&[n[0].id(), n[1].id()]).unwrap();
        (Mesh::from_submesh(tri), Mesh::from_submesh(seg), n)
    }

    /// `u = (i, 10 i)` at node `i` of the plate.
    fn displacement(plaque: &Mesh, n: &[Node], scale: f64) -> NodeField {
        let u = NodeField::new(plaque, names(&["u_x", "u_y"])).unwrap();
        let zone = u.get(0).unwrap();
        for (i, node) in n.iter().enumerate() {
            let i = i as f64 * scale;
            zone.write().set_value(node.id(), "u_x", i).unwrap();
            zone.write().set_value(node.id(), "u_y", 10.0 * i).unwrap();
        }
        u
    }

    /// `sigma_xx = 2` on the plate's cells.
    fn stress(plaque: &Mesh) -> ElementField {
        let fes = FiniteElementSpace::lagrange1(plaque).unwrap();
        let sigma = ElementField::new(
            &fes,
            names(&["sigma_xx", "sigma_yy", "sigma_zz", "sigma_xy"]),
        )
        .unwrap();
        sigma
            .get(0)
            .unwrap()
            .write()
            .set_uniform("sigma_xx", 2.0)
            .unwrap();
        sigma
    }

    fn scratch(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("pyrucast_vtm_{tag}_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    /// The text between the opening tag of array `name` and its closing tag.
    fn ascii_array<'a>(file: &'a str, name: &str) -> &'a str {
        let open = format!("Name=\"{name}\"");
        let at = file.find(&open).unwrap();
        let start = at + file[at..].find('>').unwrap() + 2;
        &file[start..start + file[start..].find("</DataArray>").unwrap()]
    }

    #[test]
    fn names_group_into_vectors_and_tensors() {
        let shape = |list: &[&str]| -> Vec<(String, Vec<Option<usize>>)> {
            vtk_arrays(&names(list))
                .into_iter()
                .map(|a| (a.name, a.components.into_iter().map(|c| c.1).collect()))
                .collect()
        };
        let grouped = shape(&[
            "u_x", "u_y", "T", "sigma_xx", "sigma_yy", "sigma_zz", "sigma_xy", "F_xx", "F_xy",
            "F_yx", "F_yy",
        ]);
        assert_eq!(
            grouped,
            [
                ("u".to_string(), vec![Some(0), Some(1), None]),
                ("T".to_string(), vec![Some(2)]),
                (
                    "sigma".to_string(),
                    vec![Some(3), Some(4), Some(5), Some(6), None, None]
                ),
                (
                    "F".to_string(),
                    vec![
                        Some(7),
                        Some(8),
                        None,
                        Some(9),
                        Some(10),
                        None,
                        None,
                        None,
                        None
                    ]
                ),
            ]
        );
        assert_eq!(
            vtk_arrays(&names(&["u_x", "u_y"]))[0].components[2].0,
            "u_z"
        );
        // Kept apart: a lone component, suffixes of two layouts, a base that
        // is a component, and a base mixing a vector and a tensor suffix.
        for apart in [
            &["sigma_y"][..],
            &["q_x", "q_xy"],
            &["v", "v_x", "v_y"],
            &["sigma_xx", "sigma_yy", "sigma_y"],
        ] {
            let arrays = shape(apart);
            assert_eq!(arrays.len(), apart.len(), "{apart:?}");
            assert!(arrays.iter().all(|(_, c)| c.len() == 1), "{apart:?}");
        }
    }

    #[test]
    fn a_field_lands_on_the_submeshes_that_carry_it() {
        let (plaque, bas, n) = plate();
        let (u, sigma) = (displacement(&plaque, &n, 1.0), stress(&plaque));
        let dir = scratch("lands");
        let written = write(
            &[("plaque".into(), &plaque), ("bas".into(), &bas)],
            &[VtkField::Node(&u), VtkField::Element(&sigma)],
            &dir.join("essai.vtm"),
            VtkEncoding::Ascii,
        )
        .unwrap();
        let vtm = std::fs::read_to_string(dir.join("essai.vtm")).unwrap();
        assert!(vtm.contains(r#"<DataSet index="0" name="plaque" file="essai/plaque.vtu"/>"#));
        assert!(vtm.contains(r#"<DataSet index="1" name="bas" file="essai/bas.vtu"/>"#));

        let plate = std::fs::read_to_string(&written[0]).unwrap();
        assert!(plate.contains(r#"<Piece NumberOfPoints="4" NumberOfCells="2">"#));
        assert!(plate.contains(r#"ComponentName0="u_x" ComponentName1="u_y" ComponentName2="u_z""#));
        assert_eq!(
            ascii_array(&plate, "u"),
            "0.0 0.0 0.0\n1.0 10.0 0.0\n2.0 20.0 0.0\n3.0 30.0 0.0\n"
        );
        assert_eq!(
            ascii_array(&plate, "sigma"),
            "2.0 0.0 0.0 0.0 0.0 0.0\n2.0 0.0 0.0 0.0 0.0 0.0\n"
        );
        assert_eq!(ascii_array(&plate, "connectivity"), "0 1 2\n0 2 3\n");
        assert_eq!(ascii_array(&plate, "offsets"), "3\n6\n");
        assert_eq!(ascii_array(&plate, "types"), "5\n5\n");

        let edge = std::fs::read_to_string(&written[1]).unwrap();
        assert!(edge.contains(r#"<Piece NumberOfPoints="2" NumberOfCells="1">"#));
        assert!(edge.contains("<PointData>\n</PointData>\n<CellData>\n</CellData>\n"));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn one_component_on_two_supports_fills_one_array() {
        let coords = Handle::new(Coords::new(2).unwrap());
        let n: Vec<Node> = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]
            .iter()
            .map(|p| Node::create_in(coords.clone(), p).unwrap())
            .collect();
        let half = |cell: [usize; 3]| {
            let mut sm = SubMesh::new(coords.clone(), ElementType::TRI3);
            sm.add_cell(&cell.map(|i| n[i].id())).unwrap();
            Handle::new(sm)
        };
        let (a, b) = (half([0, 1, 2]), half([0, 2, 3]));
        let (mesh_a, mesh_b) = (Mesh::from_zone(a.clone()), Mesh::from_zone(b.clone()));
        let mut both = Mesh::from_zone(a.clone());
        both.add_sub(b.clone()).unwrap();
        // `T` from two fields: 1 on the first half, 2 on the second.
        let on = |mesh: &Mesh, value: f64| {
            let nodes = NodeField::new(mesh, names(&["T"])).unwrap();
            let zone = nodes.get(0).unwrap();
            let ids = zone.read().support().read().connectivity().to_vec();
            for id in ids {
                zone.write().set_value(id, "T", value).unwrap();
            }
            let fes = FiniteElementSpace::lagrange1(mesh).unwrap();
            let cells = ElementField::new(&fes, names(&["T"])).unwrap();
            cells
                .get(0)
                .unwrap()
                .write()
                .set_uniform("T", value)
                .unwrap();
            (nodes, cells)
        };
        let ((na, ca), (nb, cb)) = (on(&mesh_a, 1.0), on(&mesh_b, 2.0));
        let dir = scratch("two_supports");
        let written = write(
            &[("tout".into(), &both)],
            &[
                VtkField::Node(&na),
                VtkField::Node(&nb),
                VtkField::Element(&ca),
                VtkField::Element(&cb),
            ],
            &dir.join("t.vtm"),
            VtkEncoding::Ascii,
        )
        .unwrap();
        let file = std::fs::read_to_string(&written[0]).unwrap();
        let point_data = &file[..file.find("</PointData>").unwrap()];
        let cell_data = &file[file.find("<CellData>").unwrap()..];
        // Shared nodes 0 and 2 keep the first zone's value.
        assert_eq!(ascii_array(point_data, "T"), "1.0\n1.0\n1.0\n2.0\n");
        assert_eq!(ascii_array(cell_data, "T"), "1.0\n2.0\n");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn binary_appends_the_ascii_numbers() {
        let (plaque, _bas, n) = plate();
        let u = displacement(&plaque, &n, 1.0);
        let dir = scratch("binary");
        let written = write(
            &[("plaque".into(), &plaque)],
            &[VtkField::Node(&u)],
            &dir.join("b.vtm"),
            VtkEncoding::Binary,
        )
        .unwrap();
        let bytes = std::fs::read(&written[0]).unwrap();
        let find = |pat: &str| {
            bytes
                .windows(pat.len())
                .position(|w| w == pat.as_bytes())
                .unwrap()
        };
        let marker = "<AppendedData encoding=\"raw\">\n_";
        let data = find(marker) + marker.len();
        let offset = |name: &str| -> usize {
            let at = find(&format!("Name=\"{name}\""));
            let text = std::str::from_utf8(&bytes[at..at + 200]).unwrap();
            let from = text.find("offset=\"").unwrap() + 8;
            text[from..from + text[from..].find('"').unwrap()]
                .parse()
                .unwrap()
        };
        let word = |at: usize| -> [u8; 8] { bytes[at..at + 8].try_into().unwrap() };
        // Points: their byte count, then (1, 1, 0) third.
        let points = data + offset("Points");
        assert_eq!(u64::from_le_bytes(word(points)), 96);
        let third: Vec<f64> = (0..3)
            .map(|j| f64::from_le_bytes(word(points + 8 + 48 + 8 * j)))
            .collect();
        assert_eq!(third, [1.0, 1.0, 0.0]);
        // The first cell, and the displacement of node 1.
        let cells = data + offset("connectivity") + 8;
        let first: Vec<i64> = (0..3)
            .map(|j| i64::from_le_bytes(word(cells + 8 * j)))
            .collect();
        assert_eq!(first, [0, 1, 2]);
        let u1 = data + offset("u") + 8 + 24;
        let at_one: Vec<f64> = (0..3)
            .map(|j| f64::from_le_bytes(word(u1 + 8 * j)))
            .collect();
        assert_eq!(at_one, [1.0, 10.0, 0.0]);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_series_writes_a_multiblock_per_time_and_an_index() {
        let (plaque, bas, n) = plate();
        let (rest, moved) = (
            displacement(&plaque, &n, 0.0),
            displacement(&plaque, &n, 1.0),
        );
        let mut u = Evolution::from_node_fields(&[(0.0, &rest), (30.0, &moved)], OutOfRange::Error)
            .unwrap();
        u.set_abscissa_types(names(&["t"])).unwrap();
        let sigma = stress(&plaque);
        let dir = scratch("series");
        let index = dir.join("chauffe.vtm.series");
        let written = write(
            &[("plaque".into(), &plaque), ("bas".into(), &bas)],
            &[VtkField::Evolution(&u), VtkField::Element(&sigma)],
            &index,
            VtkEncoding::Ascii,
        )
        .unwrap();
        let folder = dir.join("chauffe");
        assert_eq!(
            written,
            [
                folder.join("plaque_0000.vtu"),
                folder.join("plaque_0001.vtu"),
                folder.join("bas_0000.vtu"),
                folder.join("bas_0001.vtu"),
                folder.join("chauffe_0000.vtm"),
                folder.join("chauffe_0001.vtm"),
                index.clone(),
            ]
        );
        let json = std::fs::read_to_string(&index).unwrap();
        assert!(json.contains("{ \"name\": \"chauffe/chauffe_0000.vtm\", \"time\": 0.0 },"));
        assert!(json.contains("{ \"name\": \"chauffe/chauffe_0001.vtm\", \"time\": 30.0 }\n"));
        let vtm = std::fs::read_to_string(&written[5]).unwrap();
        assert!(vtm.contains(r#"name="plaque" file="plaque_0001.vtu""#));
        let last = std::fs::read_to_string(&written[1]).unwrap();
        assert!(ascii_array(&last, "u").starts_with("0.0 0.0 0.0\n1.0 10.0 0.0\n"));
        // The fixed field, written again at the second time.
        assert!(ascii_array(&last, "sigma").starts_with("2.0 "));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn refusals() {
        let (plaque, bas, n) = plate();
        let u = displacement(&plaque, &n, 1.0);
        let in_time = |e: Evolution, variable: &str| {
            let mut e = e;
            e.set_abscissa_types(names(&[variable])).unwrap();
            e
        };
        let scalars = in_time(
            Evolution::from_scalars(vec![(0.0, 1.0), (1.0, 2.0)], OutOfRange::Error).unwrap(),
            "t",
        );
        let of_nodes = |times: [f64; 2]| {
            Evolution::from_node_fields(&[(times[0], &u), (times[1], &u)], OutOfRange::Error)
                .unwrap()
        };
        let in_absc = of_nodes([0.0, 1.0]);
        let (one, other) = (
            in_time(of_nodes([0.0, 1.0]), "t"),
            in_time(of_nodes([0.0, 2.0]), "t"),
        );
        let dir = scratch("refusals");
        let path = dir.join("x.vtm");
        let plate = [("plaque".to_string(), &plaque)];
        let refused = |groups: &[(String, &Mesh)], fields: &[VtkField<'_>]| {
            write(groups, fields, &path, VtkEncoding::Ascii)
                .err()
                .unwrap()
                .to_string()
        };
        assert!(refused(&plate, &[VtkField::Evolution(&scalars)]).contains("scalars"));
        assert!(refused(&plate, &[VtkField::Evolution(&in_absc)]).contains("time `t`"));
        assert!(refused(
            &plate,
            &[VtkField::Evolution(&one), VtkField::Evolution(&other)]
        )
        .contains("share their times"));
        assert!(
            refused(&plate, &[VtkField::Node(&u), VtkField::Node(&u)]).contains("already carries")
        );
        assert!(
            refused(&[("a b".into(), &plaque), ("a_b".into(), &bas)], &[])
                .contains("both write a_b.vtu")
        );
        // A node field on another Coords: the same node numbers, other nodes.
        let other_coords = Handle::new(Coords::new(2).unwrap());
        let n_b: Vec<Node> = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]
            .iter()
            .map(|p| Node::create_in(other_coords.clone(), p).unwrap())
            .collect();
        let mut tri_b = SubMesh::new(other_coords, ElementType::TRI3);
        tri_b
            .add_cell(&[n_b[0].id(), n_b[1].id(), n_b[2].id()])
            .unwrap();
        tri_b
            .add_cell(&[n_b[0].id(), n_b[2].id(), n_b[3].id()])
            .unwrap();
        let plaque_b = Mesh::from_submesh(tri_b);
        let u_b = NodeField::new(&plaque_b, names(&["u_x", "u_y"])).unwrap();
        assert!(refused(&plate, &[VtkField::Node(&u_b)]).contains("mismatched Coords"));
        // An evolution of such fields, frame by frame.
        let foreign = Evolution::from_node_fields(&[(0.0, &u_b)], OutOfRange::Error).unwrap();
        assert!(
            refused(&plate, &[VtkField::Evolution(&in_time(foreign, "t"))])
                .contains("mismatched Coords")
        );
        // Nothing was written.
        assert!(!dir.join("x").exists() && !path.exists());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
