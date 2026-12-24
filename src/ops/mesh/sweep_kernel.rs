//! Sweep / extrusion mesh-construction operators.
//!
//! - [`surface_between`] — sweep between two contours (SEG2 → QUA4, SEG3 →
//!   QUA8), one cell per source segment per layer; two closed loops close the
//!   strip.
//! - [`extrude`] — translate every cell of a mesh along a vector by
//!   `n_layers` layers, bumping element dimension (SEG2 → QUA4,
//!   TRI3 → PENTA6, QUA4 → HEX8).
//! - [`revolve`] — the same layered sweep, but rotating about a centre
//!   (2-D) or an axis (3-D); a full turn closes the ring.
//! - [`volume_between`] — the 3-D companion of [`surface_between`]: sweep
//!   between two matching surface meshes (TRI3 → PENTA6, QUA4 → HEX8, and in
//!   quadratic TRI6 → PENTA15, QUA8 → HEX20).
//! - [`swept_types`] — the cell types a sweep of a given type can give.

use crate::aggregate::Aggregate;
use crate::atoms::ElementType;
use crate::atoms::NodeId;
use crate::containers::mesh::{Mesh, SubMesh};
use crate::error::{PyrucastError, Result};
use crate::handle::Handle;

/// The node row of a line mesh, read in order along it.
///
/// A SEG2 line of `n` cells gives its `n + 1` corners. A SEG3 line gives
/// `2n + 1` nodes — corner, mid-node, corner, … — the mid-node of cell `j`
/// (local index 2) sitting between its two corners. The cells must follow
/// each other (the end of cell `j` is the start of cell `j + 1`), as
/// `line`, `arc`, `circle`, `border` and `consolidate` lay them out.
pub(super) fn line_row(conn: &[NodeId], et: ElementType, n_elems: usize) -> Vec<NodeId> {
    let npc = et.nodes_per_cell();
    let mut row = Vec::with_capacity(if npc == 3 {
        2 * n_elems + 1
    } else {
        n_elems + 1
    });
    row.push(conn[0]);
    for cell in conn.chunks(npc) {
        if npc == 3 {
            row.push(cell[2]);
        }
        row.push(cell[1]);
    }
    row
}

/// Sweep between two line meshes — both SEG2, or both SEG3 — into the base
/// surface of a structured strip: `QUA4` between SEG2 lines, `QUA8` between
/// SEG3 lines. [`super::sweep::finish_surface`] then delivers the type asked.
///
/// The two lines are read as node rows ([`line_row`]) and interpolated
/// linearly, row node by row node, at evenly spaced levels between them:
/// `n_layers + 1` levels for QUA4, `2·n_layers + 1` for QUA8, whose odd
/// levels carry the mid-nodes of the edges running from one line to the
/// other. Level 0 is `mesh_a`'s own nodes and the last level `mesh_b`'s,
/// re-used (refcount incremented); the mid-nodes of SEG3 lines are re-used
/// too, so the strip follows a curved line exactly.
///
/// **Two closed loops close the strip**: when each line ends on its own first
/// node, the last column of every level *is* the first — the seam between
/// the two loops is shared, not doubled. A closed loop swept onto an open
/// line is an error.
///
/// Node order per cell (`mesh_a` side first), with `(level, column)`:
/// QUA4 `(k, j) (k, j+1) (k+1, j+1) (k+1, j)`; QUA8 the same corners on the
/// even levels and columns, then the mid-nodes of the edges in the order of
/// the QUA4 edges (`0-1`, `1-2`, `2-3`, `3-0`). In 2-D, a cell this order
/// would leave clockwise reads its two columns the other way round.
pub fn surface_between(mesh_a: &Mesh, mesh_b: &Mesh, n_layers: usize) -> Result<Mesh> {
    if n_layers == 0 {
        return Err(PyrucastError::Message("sweep: n_layers must be ≥ 1".into()));
    }
    if mesh_a.len() != 1 {
        return Err(PyrucastError::Message(
            "sweep: mesh_a must have exactly one submesh".into(),
        ));
    }
    if mesh_b.len() != 1 {
        return Err(PyrucastError::Message(
            "sweep: mesh_b must have exactly one submesh".into(),
        ));
    }
    let sm_a = mesh_a.get(0)?;
    let sm_b = mesh_b.get(0)?;
    let coords_a = sm_a.read().coords();
    let coords_b = sm_b.read().coords();
    if !coords_a.same_object(&coords_b) {
        return Err(PyrucastError::Message(
            "sweep: meshes are attached to different Coords".into(),
        ));
    }

    // Guards held for the read pass; the `Coords` write comes after.
    let (a, b) = (sm_a.read(), sm_b.read());
    let (et_a, n_elems, conn_a) = (a.element_type(), a.cell_count(), a.connectivity());
    let (et_b, n_elems_b, conn_b) = (b.element_type(), b.cell_count(), b.connectivity());

    for (name, et) in [("mesh_a", et_a), ("mesh_b", et_b)] {
        if !matches!(et, ElementType::SEG2 | ElementType::SEG3) {
            return Err(PyrucastError::Message(format!(
                "sweep: {name} must be a SEG2 or SEG3 line, got {et}"
            )));
        }
    }
    if et_a != et_b {
        return Err(PyrucastError::Message(format!(
            "sweep: mesh_a is {et_a} but mesh_b is {et_b} — both lines must be of the same degree"
        )));
    }
    let line_type = et_a;
    let element_type = if line_type == ElementType::SEG3 {
        ElementType::QUA8
    } else {
        ElementType::QUA4
    };
    if n_elems != n_elems_b {
        return Err(PyrucastError::Message(format!(
            "sweep: mesh_a has {} elements but mesh_b has {}",
            n_elems, n_elems_b
        )));
    }

    let coords = coords_a;
    let row_a = line_row(conn_a, et_a, n_elems);
    let row_b = line_row(conn_b, et_b, n_elems);
    let last = row_a.len() - 1;
    let closed_a = row_a[0] == row_a[last];
    let closed_b = row_b[0] == row_b[last];
    if closed_a != closed_b {
        let (closed, open) = if closed_a {
            ("mesh_a", "mesh_b")
        } else {
            ("mesh_b", "mesh_a")
        };
        return Err(PyrucastError::Message(format!(
            "sweep: {closed} is a closed loop but {open} is open"
        )));
    }
    let closed = closed_a;
    // Columns that own their nodes: the last one of a closed strip is the
    // first one again.
    let n_cols = if closed { last } else { last + 1 };

    let quadratic = line_type == ElementType::SEG3;
    let n_levels = if quadratic { 2 * n_layers } else { n_layers };

    // The two rows' positions, flat, `dim` numbers per column.
    let dim = coords.read().dim() as usize;
    let mut pos_a: Vec<f64> = Vec::with_capacity(n_cols * dim);
    let mut pos_b: Vec<f64> = Vec::with_capacity(n_cols * dim);
    {
        let c = coords.read();
        for col in 0..n_cols {
            pos_a.extend_from_slice(c.position(row_a[col])?);
            pos_b.extend_from_slice(c.position(row_b[col])?);
        }
    }

    // The fine grid of the strip, `width` columns per level: every node the
    // cells will read, decided once, so the cell loop below only indexes.
    // Levels 0 and `n_levels` are the two lines; the levels in between are
    // created here, laid out flat and added in one locked pass —
    // interpolating a million nodes must not mean a million write locks.
    // A QUA8 has no node where an odd level crosses an odd column (the middle
    // of a cell): odd levels of a QUA8 strip take every other column.
    let width = last + 1;
    let mut grid: Vec<NodeId> = vec![NodeId(u32::MAX); (n_levels + 1) * width];
    grid[..n_cols].copy_from_slice(&row_a[..n_cols]);
    grid[n_levels * width..n_levels * width + n_cols].copy_from_slice(&row_b[..n_cols]);
    let mut flat: Vec<f64> = Vec::with_capacity(n_levels.saturating_sub(1) * n_cols * dim);
    let mut created: u32 = 0;
    for level in 1..n_levels {
        let t = level as f64 / n_levels as f64;
        let stride = if quadratic && level % 2 == 1 { 2 } else { 1 };
        for col in (0..n_cols).step_by(stride) {
            let (a, b) = (
                &pos_a[col * dim..(col + 1) * dim],
                &pos_b[col * dim..(col + 1) * dim],
            );
            flat.extend(a.iter().zip(b).map(|(&ca, &cb)| ca + t * (cb - ca)));
            // The rank among the created nodes, turned into an id below.
            grid[level * width + col] = NodeId(created);
            created += 1;
        }
    }
    let first = coords.write().add_nodes(&flat)?.start;
    for level in 1..n_levels {
        let stride = if quadratic && level % 2 == 1 { 2 } else { 1 };
        for col in (0..n_cols).step_by(stride) {
            grid[level * width + col].0 += first;
        }
    }
    // A closed strip's last column is its first.
    if closed {
        for level in 0..=n_levels {
            grid[level * width + last] = grid[level * width];
        }
    }
    let at = |level: usize, col: usize| grid[level * width + col];

    let npc = element_type.nodes_per_cell();
    let mut conn: Vec<NodeId> = Vec::with_capacity(n_layers * n_elems * npc);
    // The columns `(c0, c1)` of a cell between two levels, right-handed in 2-D;
    // a surface in 3-D has no handedness and keeps the lines' order.
    let c = coords.read();
    let columns = |l0: usize, l1: usize, c0: usize, c1: usize| -> Result<(usize, usize)> {
        let (bottom, top) = ([at(l0, c0), at(l0, c1)], [at(l1, c0), at(l1, c1)]);
        if dim == 2 && sweeps_left_handed(&c, line_type, &bottom, &top)? {
            return Ok((c1, c0));
        }
        Ok((c0, c1))
    };
    if quadratic {
        for k in 0..n_layers {
            let (l0, lm, l1) = (2 * k, 2 * k + 1, 2 * k + 2);
            for j in 0..n_elems {
                let cm = 2 * j + 1;
                let (c0, c1) = columns(l0, l1, cm - 1, cm + 1)?;
                conn.extend_from_slice(&[
                    at(l0, c0),
                    at(l0, c1),
                    at(l1, c1),
                    at(l1, c0),
                    at(l0, cm),
                    at(lm, c1),
                    at(l1, cm),
                    at(lm, c0),
                ]);
            }
        }
    } else {
        for k in 0..n_layers {
            for j in 0..n_elems {
                let (c0, c1) = columns(k, k + 1, j, j + 1)?;
                conn.extend_from_slice(&[at(k, c0), at(k, c1), at(k + 1, c1), at(k + 1, c0)]);
            }
        }
    }
    drop(c);
    let sm = SubMesh::from_connectivity(coords.clone(), element_type, conn)?;
    // The connectivity owns the fresh nodes now; hand back the unit
    // `add_nodes` handed us.
    let owned: Vec<NodeId> = (first..first + created).map(NodeId).collect();
    coords.write().decref_all(&owned)?;
    Ok(Mesh::from_submesh(sm))
}

// ---------------------------------------------------------------------------
// Layered sweeps (`extrude`, `revolve`)
// ---------------------------------------------------------------------------

/// The node columns of a mesh: every distinct node, once.
///
/// A layered sweep works column by column — each column is one node of the
/// source mesh, replicated once per layer — so nodes shared between cells of
/// the source stay shared in the swept mesh.
struct Columns {
    /// Distinct node ids, in first-seen connectivity order.
    ids: Vec<NodeId>,
    /// Column index of each id.
    index: std::collections::HashMap<NodeId, usize>,
    /// Current position of each column.
    positions: Vec<Vec<f64>>,
}

impl Columns {
    /// Column index of `id` (every id of the source mesh has one).
    fn of(&self, id: NodeId) -> usize {
        self.index[&id]
    }
}

/// Collect the node columns of `mesh`, erroring out (as `op`) if it is empty.
fn columns(mesh: &Mesh, op: &str) -> Result<Columns> {
    let coords = mesh.coords()?;
    let mut index: std::collections::HashMap<NodeId, usize> = std::collections::HashMap::new();
    let mut ids: Vec<NodeId> = Vec::new();
    for sm in mesh {
        for &id in sm.read().connectivity() {
            index.entry(id).or_insert_with(|| {
                let col = ids.len();
                ids.push(id);
                col
            });
        }
    }
    if ids.is_empty() {
        return Err(PyrucastError::Message(format!("{op}: mesh has no cells")));
    }
    let positions: Vec<Vec<f64>> = ids
        .iter()
        .map(|&id| -> Result<Vec<f64>> { Ok(coords.read().position(id)?.to_vec()) })
        .collect::<Result<_>>()?;
    Ok(Columns {
        ids,
        index,
        positions,
    })
}

/// The cell types a sweep of `source` can give, its natural type first.
///
/// A line gives a surface — quadrangles, which can be cut into triangles and
/// promoted to degree 2, never demoted: a SEG2 line gives `QUA4`, `TRI3`,
/// `QUA8`, `QUA9`, `TRI6`; a SEG3 line `QUA8`, `QUA9`, `TRI6`. A surface gives
/// its one volume: `TRI3` → `PENTA6`, `QUA4` → `HEX8`, `TRI6` → `PENTA15`,
/// `QUA8` → `HEX20`. Empty for a type that cannot be swept.
pub(crate) fn swept_types(source: ElementType) -> &'static [ElementType] {
    use ElementType::*;
    match source {
        SEG2 => &[QUA4, TRI3, QUA8, QUA9, TRI6],
        SEG3 => &[QUA8, QUA9, TRI6],
        TRI3 => &[PENTA6],
        QUA4 => &[HEX8],
        TRI6 => &[PENTA15],
        QUA8 => &[HEX20],
        _ => &[],
    }
}

/// Why `op` cannot sweep `et` elements — a type absent from [`swept_types`].
pub(super) fn unsweepable(et: ElementType, op: &str) -> PyrucastError {
    PyrucastError::Message(format!(
        "{op}: cannot sweep {et} elements \
         (supported: SEG2, TRI3, QUA4 and their quadratic SEG3, TRI6, QUA8)"
    ))
}

/// Sweep `mesh` into `n_layers` layers of cells, the node of a column at
/// level `s` sitting where `place(base_position, s, flat)` puts it — the
/// placement appends the position to `flat`, the buffer the nodes are created
/// from, so no position is allocated on its own.
///
/// Layer 0 re-uses the source nodes (refcount incremented); levels `1..` are
/// newly created — except when `closed` is set, where the last level *is*
/// level 0 again, so a sweep that comes back onto its start (a full turn)
/// closes on itself instead of duplicating a node layer.
///
/// A **quadratic** source (SEG3, TRI6, QUA8) gives quadratic cells: every
/// node of the source — corners and mid-nodes — is copied at the whole
/// levels, and its corners alone also at the half levels `k + ½`, where the
/// mid-nodes of the edges running along the sweep sit. `place` decides where
/// a half level is: halfway along a translation, at the half angle of a
/// rotation — on the arc. Linear and quadratic zones cannot be mixed.
///
/// Each submesh of `mesh` yields one submesh of the result, cells ordered
/// layer by layer. Element mapping and node ordering (`bot`/`top` the two
/// whole levels, `v` the half level between them, at a corner):
/// - SEG2 → QUA4: `bot[0], bot[1], top[1], top[0]`
/// - TRI3 → PENTA6: `bot[0..3], top[0..3]`
/// - QUA4 → HEX8: `bot[0..4], top[0..4]`
/// - SEG3 → QUA8: `bot[0], bot[1], top[1], top[0], bot[2], v[1], top[2], v[0]`
/// - TRI6 → PENTA15: `bot[0..3], top[0..3], bot[3..6], top[3..6], v[0..3]`
/// - QUA8 → HEX20: `bot[0..4], top[0..4], bot[4..8], top[4..8], v[0..4]`
///
/// — the mid-nodes in the edge order of the linear cell (`EDGES` of
/// `qua4.rs`, `penta6.rs`, `hex8.rs`).
///
/// A **fixed** column (`fixed[col]`, a node on the rotation axis of a
/// `revolve`) does not move: it is the same node at every level. Only a line
/// cell may touch one, by one corner: its swept quadrangle closes on that
/// node into a triangle — SEG2 → TRI3, SEG3 → TRI6 —, the repeated vertex
/// dropped and the order kept. The triangles of a zone form a submesh of
/// their own, after the zone's quadrangles. Errors: a surface cell, a cell
/// with every corner fixed, or a fixed mid-node.
fn layered(
    mesh: &Mesh,
    cols: &Columns,
    n_layers: usize,
    closed: bool,
    fixed: &[bool],
    op: &str,
    place: impl Fn(&[f64], f64, &mut Vec<f64>),
) -> Result<Mesh> {
    let coords = mesh.coords()?;
    let n_cols = cols.ids.len();
    let dim = coords.read().dim() as usize;

    // Each zone's swept type, the degree of the sweep, and which columns are
    // corners: only those get a node at the half levels.
    let mut swept: Vec<(ElementType, ElementType)> = Vec::new();
    let mut quadratic: Option<bool> = None;
    let mut corner_rank: Vec<u32> = vec![u32::MAX; n_cols];
    let mut n_corner_cols: u32 = 0;
    for sm_handle in mesh {
        let s = sm_handle.read();
        let et = s.element_type();
        let swept_et = *swept_types(et).first().ok_or_else(|| unsweepable(et, op))?;
        if swept_et.topological_dim() > dim {
            return Err(PyrucastError::Message(format!(
                "{op}: sweeping {et} elements produces {swept_et}, which needs 3-D coordinates \
                 (the mesh is {dim}-D)"
            )));
        }
        let is_quadratic = et.as_kind().is_quadratic();
        if quadratic.is_some_and(|q| q != is_quadratic) {
            return Err(PyrucastError::Message(format!(
                "{op}: linear and quadratic zones cannot be swept together"
            )));
        }
        quadratic = Some(is_quadratic);
        swept.push((et, swept_et));
        let (npc, corners) = (et.nodes_per_cell(), et.as_kind().corner_count());
        for cell in s.connectivity().chunks(npc) {
            let n_fixed = cell[..corners]
                .iter()
                .filter(|&&id| fixed[cols.of(id)])
                .count();
            if n_fixed > 0 && et.topological_dim() != 1 {
                return Err(PyrucastError::Message(format!(
                    "{op}: a node of a {et} cell lies on the rotation axis, which would collapse \
                     the cell (only a line may touch the axis; move the source off it)"
                )));
            }
            if n_fixed == corners {
                return Err(PyrucastError::Message(format!(
                    "{op}: a {et} cell lies on the rotation axis — it would sweep nothing"
                )));
            }
            if cell[corners..].iter().any(|&id| fixed[cols.of(id)]) {
                return Err(PyrucastError::Message(format!(
                    "{op}: a mid-node of a {et} cell lies on the rotation axis"
                )));
            }
            for &id in &cell[..corners] {
                let col = cols.of(id);
                if corner_rank[col] == u32::MAX && !fixed[col] {
                    corner_rank[col] = n_corner_cols;
                    n_corner_cols += 1;
                }
            }
        }
    }
    let quadratic = quadratic.unwrap_or(false);
    let n_half = if quadratic { n_layers } else { 0 };

    // Whole levels 1..=last_created for every column, then the half levels
    // for the corner columns — laid out flat and created in one locked pass:
    // a swept solid is where a node-at-a-time creation costs the most.
    // A fixed column gets no node of its own: its source node stands at every
    // level. `free_rank` numbers the others, the ones a level creates.
    let mut free_rank: Vec<u32> = vec![u32::MAX; n_cols];
    let mut free_cols: Vec<usize> = Vec::with_capacity(n_cols);
    for (col, rank) in free_rank.iter_mut().enumerate() {
        if !fixed[col] {
            *rank = free_cols.len() as u32;
            free_cols.push(col);
        }
    }
    let n_free = free_cols.len();
    let last_created = if closed { n_layers - 1 } else { n_layers };
    let n_created = last_created * n_free + n_half * n_corner_cols as usize;
    let mut flat: Vec<f64> = Vec::with_capacity(n_created * dim);
    for k in 1..=last_created {
        for &c in &free_cols {
            place(&cols.positions[c], k as f64, &mut flat);
        }
    }
    let mut corners_in_order: Vec<usize> = vec![0; n_corner_cols as usize];
    for (col, &rank) in corner_rank.iter().enumerate() {
        if rank != u32::MAX {
            corners_in_order[rank as usize] = col;
        }
    }
    for k in 0..n_half {
        for &c in &corners_in_order {
            place(&cols.positions[c], k as f64 + 0.5, &mut flat);
        }
    }
    let first = coords.write().add_nodes(&flat)?.start;

    // The node of every column at every level, decided once, so the cell
    // loop below only indexes: `whole` at the whole levels 0..=n_layers (a
    // closed sweep's last level is its first), `halves` at the half levels
    // k + ½, for the corner columns.
    // Each column's node at a level is `base + level · step`, decided once per
    // column: a fixed column's source node at every level (step 0), a free
    // one's created node. The level loops below only add.
    let first_half = first + (last_created * n_free) as u32;
    let whole_base: Vec<u32> = (0..n_cols)
        .map(|col| {
            if fixed[col] {
                cols.ids[col].0
            } else {
                first + free_rank[col]
            }
        })
        .collect();
    let whole_step: Vec<u32> = fixed
        .iter()
        .map(|&f| if f { 0 } else { n_free as u32 })
        .collect();
    // Half levels: the corner columns' created nodes, a fixed column's source
    // node, and no node for a mid-node column (never read).
    let half_base: Vec<u32> = (0..n_cols)
        .map(|col| match (corner_rank[col], fixed[col]) {
            (rank, _) if rank != u32::MAX => first_half + rank,
            (_, true) => cols.ids[col].0,
            _ => u32::MAX,
        })
        .collect();
    let half_step: Vec<u32> = corner_rank
        .iter()
        .map(|&rank| if rank != u32::MAX { n_corner_cols } else { 0 })
        .collect();

    let mut whole: Vec<NodeId> = Vec::with_capacity((n_layers + 1) * n_cols);
    whole.extend_from_slice(&cols.ids);
    for k in 0..last_created as u32 {
        whole.extend(
            whole_base
                .iter()
                .zip(&whole_step)
                .map(|(&base, &step)| NodeId(base + k * step)),
        );
    }
    if closed {
        whole.extend_from_slice(&cols.ids);
    }
    let mut halves: Vec<NodeId> = Vec::with_capacity(n_half * n_cols);
    for k in 0..n_half as u32 {
        halves.extend(
            half_base
                .iter()
                .zip(&half_step)
                .map(|(&base, &step)| NodeId(base + k * step)),
        );
    }

    let mut result = Mesh::empty();
    for (sm_handle, &(et, swept_et)) in mesh.into_iter().zip(&swept) {
        // Guard held for this zone's pass: what follows only reads.
        let s = sm_handle.read();
        let npc = et.nodes_per_cell();
        // The zone's cells as column indices, looked up once rather than once
        // per layer, and sorted once by what they sweep into: a quadrangle, or
        // a triangle closing on the axis at local node 0 or 1. The layer loop
        // below then only indexes.
        let mut regular: Vec<usize> = Vec::with_capacity(s.connectivity().len());
        let mut on_axis: [Vec<usize>; 2] = [Vec::new(), Vec::new()];
        for cell in s.connectivity().chunks(npc) {
            let cell_cols = cell.iter().map(|&id| cols.of(id));
            match (0..2).find(|&i| et.topological_dim() == 1 && fixed[cols.of(cell[i])]) {
                Some(i) => on_axis[i].extend(cell_cols),
                None => regular.extend(cell_cols),
            }
        }
        let levels_of = |k: usize| -> [&[NodeId]; 3] {
            [
                &whole[k * n_cols..(k + 1) * n_cols],
                &whole[(k + 1) * n_cols..(k + 2) * n_cols],
                if quadratic {
                    &halves[k * n_cols..(k + 1) * n_cols]
                } else {
                    &[]
                },
            ]
        };

        let pattern = sweep_pattern(et);
        let mut out: Vec<NodeId> =
            Vec::with_capacity(n_layers * regular.len() / npc * pattern.len());
        for k in 0..n_layers {
            let levels = levels_of(k);
            for cell in regular.chunks(npc) {
                out.extend(pattern.iter().map(|&(level, i)| levels[level][cell[i]]));
            }
        }
        let n_triangles = (on_axis[0].len() + on_axis[1].len()) / npc;
        if !out.is_empty() || n_triangles == 0 {
            result.add_sub(Handle::new(SubMesh::from_connectivity(
                coords.clone(),
                swept_et,
                out,
            )?))?;
        }
        if n_triangles > 0 {
            let (triangle, closed_on) = axis_patterns(et);
            let mut out: Vec<NodeId> =
                Vec::with_capacity(n_layers * n_triangles * triangle.nodes_per_cell());
            for k in 0..n_layers {
                let levels = levels_of(k);
                for (cells, pattern) in on_axis.iter().zip(closed_on) {
                    for cell in cells.chunks(npc) {
                        out.extend(pattern.iter().map(|&(level, i)| levels[level][cell[i]]));
                    }
                }
            }
            result.add_sub(Handle::new(SubMesh::from_connectivity(
                coords.clone(),
                triangle,
                out,
            )?))?;
        }
    }

    // The swept zones own the fresh nodes now; hand back the unit `add_nodes`
    // handed us.
    let owned: Vec<NodeId> = (first..first + n_created as u32).map(NodeId).collect();
    coords.write().decref_all(&owned)?;
    Ok(result)
}

/// The cell a layered sweep builds from a source cell, as `(level, local)`
/// pairs in the swept cell's node order: level 0 the layer's bottom, 1 its
/// top, 2 its half level; `local` the source cell's node.
fn sweep_pattern(et: ElementType) -> &'static [(usize, usize)] {
    const B: usize = 0;
    const T: usize = 1;
    const H: usize = 2;
    match et {
        ElementType::SEG2 => &[(B, 0), (B, 1), (T, 1), (T, 0)],
        ElementType::TRI3 => &[(B, 0), (B, 1), (B, 2), (T, 0), (T, 1), (T, 2)],
        ElementType::QUA4 => &[
            (B, 0),
            (B, 1),
            (B, 2),
            (B, 3),
            (T, 0),
            (T, 1),
            (T, 2),
            (T, 3),
        ],
        ElementType::SEG3 => &[
            (B, 0),
            (B, 1),
            (T, 1),
            (T, 0),
            (B, 2),
            (H, 1),
            (T, 2),
            (H, 0),
        ],
        ElementType::TRI6 => &[
            (B, 0),
            (B, 1),
            (B, 2),
            (T, 0),
            (T, 1),
            (T, 2),
            (B, 3),
            (B, 4),
            (B, 5),
            (T, 3),
            (T, 4),
            (T, 5),
            (H, 0),
            (H, 1),
            (H, 2),
        ],
        // QUA8, the last type `swept_types` admits.
        _ => &[
            (B, 0),
            (B, 1),
            (B, 2),
            (B, 3),
            (T, 0),
            (T, 1),
            (T, 2),
            (T, 3),
            (B, 4),
            (B, 5),
            (B, 6),
            (B, 7),
            (T, 4),
            (T, 5),
            (T, 6),
            (T, 7),
            (H, 0),
            (H, 1),
            (H, 2),
            (H, 3),
        ],
    }
}

/// The triangle a line cell sweeps into when one of its corners stays on the
/// rotation axis, and its pattern for each corner that can: the quadrangle of
/// [`sweep_pattern`] with the repeated vertex dropped, its order kept.
///
/// - SEG2 → TRI3, from `bot[0], bot[1], top[1], top[0]`: node 0 fixed gives
///   `bot[0], bot[1], top[1]`; node 1 fixed, `bot[0], bot[1], top[0]`;
/// - SEG3 → TRI6, from the QUA8 `bot[0], bot[1], top[1], top[0], bot[2],
///   v[1], top[2], v[0]`: the collapsed edge's mid-node goes with it — node 0
///   fixed gives `bot[0], bot[1], top[1], bot[2], v[1], top[2]`; node 1 fixed,
///   `bot[0], bot[1], top[0], bot[2], top[2], v[0]` (edges `0-1`, `1-2`, `2-0`).
fn axis_patterns(et: ElementType) -> (ElementType, [&'static [(usize, usize)]; 2]) {
    const B: usize = 0;
    const T: usize = 1;
    const H: usize = 2;
    match et {
        ElementType::SEG2 => (
            ElementType::TRI3,
            [&[(B, 0), (B, 1), (T, 1)], &[(B, 0), (B, 1), (T, 0)]],
        ),
        // SEG3, the other line `layered` lets touch the axis.
        _ => (
            ElementType::TRI6,
            [
                &[(B, 0), (B, 1), (T, 1), (B, 2), (H, 1), (T, 2)],
                &[(B, 0), (B, 1), (T, 0), (B, 2), (T, 2), (H, 0)],
            ],
        ),
    }
}

/// Extrude a mesh by `n_layers` layers along `vector`.
///
/// `vector` is the **total** displacement; each intermediate
/// layer is placed at an evenly spaced fraction. Supported element types:
/// SEG2 → QUA4, TRI3 → PENTA6, QUA4 → HEX8, and their quadratic siblings
/// SEG3 → QUA8, TRI6 → PENTA15, QUA8 → HEX20 — the source's mid-nodes are
/// copied on every layer, and each edge along the extrusion gets its
/// mid-node halfway. Other types produce an error.
///
/// Nodes shared between cells in the source mesh remain shared in the
/// extruded mesh. Source nodes are re-used (refcount incremented);
/// intermediate layer nodes are newly created.
///
/// Every cell that fills the space — a line extruded in 2-D, a surface in
/// 3-D — comes out **right-handed** (positive jacobian), whatever the side
/// `vector` points to: a source cell whose sweep would be left-handed (a
/// segment extruded to its right, a facet extruded against its normal) is
/// swept from its reversed copy, [`ElementType::reversal_permutation`]. A
/// line extruded in 3-D gives a surface, which has no handedness: its cells
/// keep the source's order.
///
/// Node ordering, `bot` being the source cell, reversed when it had to be:
/// - QUA4: `bot[0], bot[1], top[1], top[0]`
/// - PENTA6: `bot[0..3], top[0..3]`
/// - HEX8: `bot[0..4], top[0..4]`
/// - QUA8, PENTA15, HEX20: the corners as above, then the mid-nodes in the
///   edge order of the linear cell — those of the bottom face, of the top
///   face, then of the edges along the extrusion.
pub fn extrude(mesh: &Mesh, vector: &[f64], n_layers: usize) -> Result<Mesh> {
    if n_layers == 0 {
        return Err(PyrucastError::Message(
            "extrude: n_layers must be ≥ 1".into(),
        ));
    }
    let dim = mesh.coords()?.read().dim() as usize;
    if vector.len() != dim {
        return Err(PyrucastError::Message(format!(
            "extrude: vector has {} components but node dimension is {}",
            vector.len(),
            dim
        )));
    }

    // A cell whose sweep along `vector` would be left-handed is swept from
    // its reversed copy, so that every extruded cell has a positive jacobian.
    let flipped = right_handed_source(mesh, vector)?;
    let source = flipped.as_ref().unwrap_or(mesh);
    let cols = columns(source, "extrude")?;
    let step: Vec<f64> = vector.iter().map(|&d| d / n_layers as f64).collect();
    layered(
        source,
        &cols,
        n_layers,
        false,
        &vec![false; cols.ids.len()],
        "extrude",
        |base, level, out| {
            out.extend(base.iter().zip(step.iter()).map(|(&c, &s)| c + level * s));
        },
    )
}

/// The copy of `mesh` whose cells sweep right-handed along `direction`, or
/// `None` when every cell already does (or when the sweep does not fill the
/// space: a line in 3-D).
///
/// The sign of a cell is that of its corners' orientation against the sweep:
/// `(x₁ − x₀) × d` for a segment in 2-D, `n · d` for a facet in 3-D with `n`
/// the normal of its winding — `(x₁ − x₀) × (x₂ − x₀)` for a triangle,
/// `(x₂ − x₀) × (x₃ − x₁)` for a quadrangle. A negative sign reverses the cell
/// through [`ElementType::reversal_permutation`], mid-nodes included.
fn right_handed_source(mesh: &Mesh, direction: &[f64]) -> Result<Option<Mesh>> {
    let coords = mesh.coords()?;
    let dim = coords.read().dim() as usize;
    let mut zones: Vec<(ElementType, Vec<NodeId>, bool)> = Vec::new();
    let mut any = false;
    {
        let c = coords.read();
        for sm_handle in mesh {
            let s = sm_handle.read();
            let et = s.element_type();
            let npc = et.nodes_per_cell();
            let mut conn = s.connectivity().to_vec();
            let mut flipped = false;
            if et.topological_dim() + 1 == dim {
                for cell in conn.chunks_mut(npc) {
                    if sweep_sign(&c, et, cell, direction)? < 0.0 {
                        reverse(et, cell);
                        flipped = true;
                    }
                }
            }
            any |= flipped;
            zones.push((et, conn, flipped));
        }
    }
    if !any {
        return Ok(None);
    }
    let mut out = Mesh::empty();
    for (sm_handle, (et, conn, flipped)) in mesh.into_iter().zip(zones) {
        if flipped {
            out.add_sub(Handle::new(SubMesh::from_connectivity(
                coords.clone(),
                et,
                conn,
            )?))?;
        } else {
            out.add_sub(sm_handle.clone())?;
        }
    }
    Ok(Some(out))
}

/// Whether the cell swept from a face `bottom` to the face `top` facing it, node
/// by node, would come out left-handed: the [`sweep_sign`] of `bottom` along the
/// way from the middle of its corners to the middle of those of `top`.
fn sweeps_left_handed(
    coords: &crate::coords::Coords,
    face: ElementType,
    bottom: &[NodeId],
    top: &[NodeId],
) -> Result<bool> {
    let corners = face.as_kind().corner_count();
    let mut way = [0.0; 3];
    for (&a, &b) in bottom.iter().zip(top).take(corners) {
        let ends = coords.position(a)?.iter().zip(coords.position(b)?);
        for (w, (&from, &to)) in way.iter_mut().zip(ends) {
            *w += (to - from) / corners as f64;
        }
    }
    Ok(sweep_sign(coords, face, bottom, &way)? < 0.0)
}

/// Reverse the orientation of one cell, in place, mid-nodes included
/// ([`ElementType::reversal_permutation`]).
fn reverse(et: ElementType, cell: &mut [NodeId]) {
    // HEX27 is the largest cell.
    let mut old = [NodeId(0); 27];
    let old = &mut old[..cell.len()];
    old.copy_from_slice(cell);
    for (slot, &from) in cell.iter_mut().zip(et.reversal_permutation()) {
        *slot = old[from];
    }
}

/// The orientation of a source cell against the sweep `d` (see
/// [`right_handed_source`]): positive for a right-handed swept cell.
fn sweep_sign(
    coords: &crate::coords::Coords,
    et: ElementType,
    cell: &[NodeId],
    d: &[f64],
) -> Result<f64> {
    let p = |i: usize| coords.position(cell[i]);
    let sub = |a: &[f64], b: &[f64]| {
        [
            a[0] - b[0],
            a[1] - b[1],
            a.get(2).map_or(0.0, |&z| z - b[2]),
        ]
    };
    let cross = |u: [f64; 3], v: [f64; 3]| {
        [
            u[1] * v[2] - u[2] * v[1],
            u[2] * v[0] - u[0] * v[2],
            u[0] * v[1] - u[1] * v[0],
        ]
    };
    let d3 = [d[0], d[1], d.get(2).copied().unwrap_or(0.0)];
    let normal = match et.topological_dim() {
        // A segment in 2-D: its "normal" is the z-axis, the sign that of
        // (x₁ − x₀) × d.
        1 => {
            let e = sub(p(1)?, p(0)?);
            return Ok(e[0] * d3[1] - e[1] * d3[0]);
        }
        _ if et.as_kind().corner_count() == 3 => cross(sub(p(1)?, p(0)?), sub(p(2)?, p(0)?)),
        _ => cross(sub(p(2)?, p(0)?), sub(p(3)?, p(1)?)),
    };
    Ok(normal[0] * d3[0] + normal[1] * d3[1] + normal[2] * d3[2])
}

/// Revolve a mesh by `n_layers` layers over a total `angle` (radians) — the
/// rotational companion of [`extrude`].
///
/// Every node is swept along the circle it describes about the rotation
/// centre (2-D) or axis (3-D), and consecutive angular positions are linked
/// by one layer of cells: SEG2 → QUA4, TRI3 → PENTA6, QUA4 → HEX8, and in
/// quadratic SEG3 → QUA8, TRI6 → PENTA15, QUA8 → HEX20 — the mid-node of an
/// edge along the sweep sits at the half angle, on the arc.
///
/// - **2-D** (`center` has 2 components): revolution about the point
///   `center`, counterclockwise for a positive `angle`; `axis` is ignored.
///   Only SEG2 sources make sense there (a surface would sweep a 3-D solid,
///   which 2-D coordinates cannot hold).
/// - **3-D** (`center` has 3 components): revolution about the line through
///   `center` directed by `axis` (Rodrigues' formula, right-handed about
///   `axis`); `axis` is required and need not be normalized.
///
/// `angle` runs up to a full turn (`|angle| ≤ 2π`); a full turn **closes**
/// the sweep — the last node layer is the first one again, so the ring has
/// no seam and no duplicated nodes.
///
/// A **line** may touch the axis by one corner: that node stays put, and the
/// cells touching it close into triangles — SEG2 → TRI3, SEG3 → TRI6 —, a
/// submesh of their own after the quadrangles of their zone. A line from the
/// axis to the rim thus revolves into a disc sector, fan at the centre, ring
/// around it, one node at the centre. A surface cell may not touch the axis
/// (its prism would collapse), nor may a line lie along it.
///
/// Nodes shared between cells in the source mesh remain shared in the result.
/// Source nodes are re-used (refcount incremented); the other layers are
/// newly created. Node ordering per layer is [`extrude`]'s.
///
/// A negative `angle` sweeps the cells the other way round and turns them
/// inside out — call [`invert`](fn@super::invert) on the result, or revolve
/// by a positive angle from the mirrored source.
/// ([`orient`](fn@super::orient) would not do: the cells are consistent with
/// each other, all inside out alike.)
pub fn revolve(
    mesh: &Mesh,
    angle: f64,
    n_layers: usize,
    center: &[f64],
    axis: Option<&[f64]>,
) -> Result<Mesh> {
    const TWO_PI: f64 = std::f64::consts::TAU;
    // Relative slack on the full-turn test: enough to catch a 360° written
    // as `2 * PI` or accumulated in degrees, tight enough not to swallow a
    // deliberately-not-quite-closed sweep.
    const TURN_TOL: f64 = 1e-9;

    if n_layers == 0 {
        return Err(PyrucastError::Message(
            "revolve: n_layers must be ≥ 1".into(),
        ));
    }
    if !angle.is_finite() || angle == 0.0 {
        return Err(PyrucastError::Message(
            "revolve: angle must be a non-zero, finite number of radians".into(),
        ));
    }
    if angle.abs() > TWO_PI * (1.0 + TURN_TOL) {
        return Err(PyrucastError::Message(format!(
            "revolve: angle {angle} rad exceeds a full turn (|angle| ≤ 2π); \
             revolve by 2π to close the ring"
        )));
    }
    let closed = (angle.abs() - TWO_PI).abs() <= TWO_PI * TURN_TOL;

    let dim = mesh.coords()?.read().dim() as usize;
    if center.len() != dim {
        return Err(PyrucastError::Message(format!(
            "revolve: center has {} components but the mesh is {}-D",
            center.len(),
            dim
        )));
    }

    // Unit axis (3-D only); in 2-D the rotation is fully set by `center`.
    let unit_axis: Option<[f64; 3]> = match dim {
        2 => None,
        3 => {
            let axis = axis.ok_or_else(|| {
                PyrucastError::Message("revolve: a 3-D mesh needs a rotation axis".into())
            })?;
            if axis.len() != 3 {
                return Err(PyrucastError::Message(format!(
                    "revolve: axis has {} components but must be 3-D",
                    axis.len()
                )));
            }
            let norm = (axis[0] * axis[0] + axis[1] * axis[1] + axis[2] * axis[2]).sqrt();
            if norm == 0.0 {
                return Err(PyrucastError::Message(
                    "revolve: axis must be non-zero".into(),
                ));
            }
            Some([axis[0] / norm, axis[1] / norm, axis[2] / norm])
        }
        other => {
            return Err(PyrucastError::Message(format!(
                "revolve: only 2-D and 3-D meshes are supported (got {other}-D)"
            )))
        }
    };

    let cols = columns(mesh, "revolve")?;

    // Every node must be off the axis, else the cells touching it collapse.
    // The test is relative to the widest radius, so it is scale-free.
    let radius = |p: &[f64]| -> f64 {
        match unit_axis {
            None => ((p[0] - center[0]).powi(2) + (p[1] - center[1]).powi(2)).sqrt(),
            Some(u) => {
                let v = [p[0] - center[0], p[1] - center[1], p[2] - center[2]];
                let along = v[0] * u[0] + v[1] * u[1] + v[2] * u[2];
                (v.iter().map(|x| x * x).sum::<f64>() - along * along)
                    .max(0.0)
                    .sqrt()
            }
        }
    };
    let radii: Vec<f64> = cols.positions.iter().map(|p| radius(p)).collect();
    let max_radius = radii.iter().cloned().fold(0.0, f64::max);
    if max_radius == 0.0 {
        return Err(PyrucastError::Message(
            "revolve: the whole mesh lies on the rotation axis — it would sweep nothing".into(),
        ));
    }
    // A node on the axis stays where it is; `layered` closes the line cells
    // touching it into triangles, and refuses the rest.
    let fixed: Vec<bool> = radii.iter().map(|&r| r <= 1e-10 * max_radius).collect();

    let step = angle / n_layers as f64;
    // The rotation is chosen once, outside the per-node placement.
    match unit_axis {
        None => layered(
            mesh,
            &cols,
            n_layers,
            closed,
            &fixed,
            "revolve",
            |base, level, out| {
                let (sin, cos) = (step * level).sin_cos();
                let (x, y) = (base[0] - center[0], base[1] - center[1]);
                out.extend_from_slice(&[
                    center[0] + cos * x - sin * y,
                    center[1] + sin * x + cos * y,
                ]);
            },
        ),
        Some(u) => layered(
            mesh,
            &cols,
            n_layers,
            closed,
            &fixed,
            "revolve",
            |base, level, out| {
                let (sin, cos) = (step * level).sin_cos();
                let v = [
                    base[0] - center[0],
                    base[1] - center[1],
                    base[2] - center[2],
                ];
                // Rodrigues: v' = v cosθ + (u×v) sinθ + u (u·v)(1−cosθ).
                let cross = [
                    u[1] * v[2] - u[2] * v[1],
                    u[2] * v[0] - u[0] * v[2],
                    u[0] * v[1] - u[1] * v[0],
                ];
                let along = (u[0] * v[0] + u[1] * v[1] + u[2] * v[2]) * (1.0 - cos);
                out.extend_from_slice(&[
                    center[0] + v[0] * cos + cross[0] * sin + u[0] * along,
                    center[1] + v[1] * cos + cross[1] * sin + u[1] * along,
                    center[2] + v[2] * cos + cross[2] * sin + u[2] * along,
                ]);
            },
        ),
    }
}

/// Sweep between two matching surface meshes to produce a solid mesh —
/// the 3-D companion of [`surface_between`].
///
/// Cell `i` of `mesh_a` is paired with cell `i` of `mesh_b`, node by node
/// (local node `j` of one matches local node `j` of the other), just as
/// [`surface_between`] pairs two contours. `n_layers` ≥ 1 layers of solid
/// cells are built between the two faces; intermediate node layers are
/// linearly interpolated. Endpoint nodes from both meshes are re-used
/// (refcount incremented); intermediate nodes are created.
///
/// Both meshes must be single-submesh meshes of the **same** surface
/// element type, with the same number of cells, attached to the same
/// `Coords`. The node correspondence read off the connectivity must be
/// consistent — a node shared by two cells of `mesh_a` must map to the same
/// node of `mesh_b` in both.
///
/// A **quadratic** surface gives quadratic cells, as in [`layered`]: every
/// node of the faces — corners and mid-nodes — is interpolated at the whole
/// levels, and the corners alone also at the half levels `k + ½`, where the
/// mid-nodes of the edges running from one face to the other sit.
///
/// Element mapping and node ordering, those of [`layered`] (bottom face =
/// `mesh_a` side, `v` the half level):
/// - TRI3 → PENTA6: `bot[0..3], top[0..3]`
/// - QUA4 → HEX8: `bot[0..4], top[0..4]`
/// - TRI6 → PENTA15: `bot[0..3], top[0..3], bot[3..6], top[3..6], v[0..3]`
/// - QUA8 → HEX20: `bot[0..4], top[0..4], bot[4..8], top[4..8], v[0..4]`
///
/// A cell that would come out left-handed is swept from its reversed faces, as
/// [`extrude`] does.
pub fn volume_between(mesh_a: &Mesh, mesh_b: &Mesh, n_layers: usize) -> Result<Mesh> {
    if n_layers == 0 {
        return Err(PyrucastError::Message("sweep: n_layers must be ≥ 1".into()));
    }
    if mesh_a.len() != 1 || mesh_b.len() != 1 {
        return Err(PyrucastError::Message(
            "sweep: both meshes must have exactly one submesh".into(),
        ));
    }
    let sm_a = mesh_a.get(0)?;
    let sm_b = mesh_b.get(0)?;
    let coords = sm_a.read().coords();
    let coords_b = sm_b.read().coords();
    if !coords.same_object(&coords_b) {
        return Err(PyrucastError::Message(
            "sweep: meshes are attached to different Coords".into(),
        ));
    }

    // Guards held for the read pass; the `Coords` write comes after.
    let (a, b) = (sm_a.read(), sm_b.read());
    let (et_a, conn_a) = (a.element_type(), a.connectivity());
    let (et_b, conn_b) = (b.element_type(), b.connectivity());
    if et_a != et_b {
        return Err(PyrucastError::Message(format!(
            "sweep: element types differ ({et_a} vs {et_b})"
        )));
    }
    let solid_et = match swept_types(et_a).first() {
        Some(&solid) if et_a.topological_dim() == 2 => solid,
        _ => return Err(unsweepable(et_a, "sweep")),
    };
    let npc = et_a.nodes_per_cell();
    let n_cells = conn_a.len() / npc;
    if conn_b.len() / npc != n_cells {
        return Err(PyrucastError::Message(format!(
            "sweep: mesh_a has {} cells but mesh_b has {}",
            n_cells,
            conn_b.len() / npc
        )));
    }

    // Node correspondence: unique mesh_a node → paired mesh_b node, plus a
    // stable column order (first-seen). A shared node must map consistently.
    let mut pair: std::collections::HashMap<NodeId, NodeId> = std::collections::HashMap::new();
    let mut col_map: std::collections::HashMap<NodeId, usize> = std::collections::HashMap::new();
    let mut cols_a: Vec<NodeId> = Vec::new();
    let mut cols_b: Vec<NodeId> = Vec::new();
    for (&a_id, &b_id) in conn_a.iter().zip(conn_b.iter()) {
        match pair.get(&a_id) {
            Some(&existing) if existing != b_id => {
                return Err(PyrucastError::Message(
                    "sweep: inconsistent node correspondence between the two meshes".into(),
                ));
            }
            Some(_) => {}
            None => {
                pair.insert(a_id, b_id);
                col_map.insert(a_id, cols_a.len());
                cols_a.push(a_id);
                cols_b.push(b_id);
            }
        }
    }
    let n_cols = cols_a.len();
    let col = |id: NodeId| col_map[&id];

    // The corner columns, numbered: only those get a node at the half levels.
    let corners = et_a.as_kind().corner_count();
    let quadratic = et_a.as_kind().is_quadratic();
    let mut corner_rank: Vec<u32> = vec![u32::MAX; n_cols];
    let mut corner_cols: Vec<usize> = Vec::new();
    if quadratic {
        for cell in conn_a.chunks(npc) {
            for &id in &cell[..corners] {
                let c = col(id);
                if corner_rank[c] == u32::MAX {
                    corner_rank[c] = corner_cols.len() as u32;
                    corner_cols.push(c);
                }
            }
        }
    }

    let base_a: Vec<Vec<f64>> = cols_a
        .iter()
        .map(|&id| -> Result<Vec<f64>> { Ok(coords.read().position(id)?.to_vec()) })
        .collect::<Result<_>>()?;
    let base_b: Vec<Vec<f64>> = cols_b
        .iter()
        .map(|&id| -> Result<Vec<f64>> { Ok(coords.read().position(id)?.to_vec()) })
        .collect::<Result<_>>()?;

    // Layer 0 is `mesh_a`'s own nodes and layer `n_layers` is `mesh_b`'s; the
    // interpolated whole levels in between, then the half levels of the
    // corner columns, are laid out flat and created in one locked pass.
    let inner = n_layers - 1;
    let n_created = inner * n_cols
        + if quadratic {
            n_layers * corner_cols.len()
        } else {
            0
        };
    let dim = base_a.first().map_or(0, Vec::len);
    let mut flat: Vec<f64> = Vec::with_capacity(n_created * dim);
    let mut interpolate = |c: usize, t: f64| {
        flat.extend(
            base_a[c]
                .iter()
                .zip(base_b[c].iter())
                .map(|(&ca, &cb)| ca + t * (cb - ca)),
        );
    };
    for k in 1..n_layers {
        for c in 0..n_cols {
            interpolate(c, k as f64 / n_layers as f64);
        }
    }
    if quadratic {
        for k in 0..n_layers {
            for &c in &corner_cols {
                interpolate(c, (k as f64 + 0.5) / n_layers as f64);
            }
        }
    }
    let first = coords.write().add_nodes(&flat)?.start;
    let first_half = first + (inner * n_cols) as u32;
    // Node at whole level k, column c; and at the half level k + ½.
    let whole = |k: usize, c: usize| -> NodeId {
        if k == 0 {
            cols_a[c]
        } else if k == n_layers {
            cols_b[c]
        } else {
            NodeId(first + ((k - 1) * n_cols + c) as u32)
        }
    };
    let half = |k: usize, c: usize| -> NodeId {
        NodeId(first_half + (k * corner_cols.len()) as u32 + corner_rank[c])
    };

    let pattern = sweep_pattern(et_a);
    let mut out: Vec<NodeId> = Vec::with_capacity(n_layers * n_cells * pattern.len());
    let c = coords.read();
    let mut bottom = vec![NodeId(0); npc];
    let mut top = vec![NodeId(0); npc];
    let mut cell = vec![NodeId(0); npc];
    for k in 0..n_layers {
        for source in conn_a.chunks(npc) {
            cell.copy_from_slice(source);
            for (i, &id) in source.iter().enumerate() {
                (bottom[i], top[i]) = (whole(k, col(id)), whole(k + 1, col(id)));
            }
            if sweeps_left_handed(&c, et_a, &bottom, &top)? {
                reverse(et_a, &mut cell);
            }
            out.extend(pattern.iter().map(|&(level, i)| {
                let c = col(cell[i]);
                match level {
                    0 => whole(k, c),
                    1 => whole(k + 1, c),
                    _ => half(k, c),
                }
            }));
        }
    }
    drop(c);
    let sm_out = SubMesh::from_connectivity(coords.clone(), solid_et, out)?;
    // The solid owns the fresh nodes now; hand back the unit `add_nodes`
    // handed us.
    let owned: Vec<NodeId> = (first..first + n_created as u32).map(NodeId).collect();
    coords.write().decref_all(&owned)?;
    Ok(Mesh::from_submesh(sm_out))
}
