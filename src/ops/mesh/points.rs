//! Node selection by geometric region.
//!
//! Every operator here answers the same question with a different region:
//! *which nodes of this mesh sit in (or on) that shape?* They all share one
//! signature, so they compose and read alike:
//!
//! ```text
//! points_<in|on|below>_<shape>(mesh, …geometry…, tol) -> Mesh (POI1)
//! ```
//!
//! The result mirrors `mesh` **submesh by submesh** — same order, one POI1
//! submesh per input submesh, **possibly empty** — so a selection keeps the
//! zoning of its source and the caller can tell *which* zone a node came
//! from. Use [`consolidate`](fn@super::consolidate) to fuse the zones into a
//! single POI1 zone, or index the result to work zone by zone.
//!
//! The one query that does *not* return a mesh is the nearest node, which by
//! construction picks exactly one node. It is therefore not an operator at all
//! but a **method** of the mesh —
//! [`Mesh::nearest_node`](crate::containers::mesh::Mesh::nearest_node) — and it
//! returns a [`Node`](crate::atoms::Node).
//!
//! # Tolerance
//!
//! Every operator takes `tol`, the geometric precision of the test, measured
//! as a **distance to the region's surface**. `tol = None` asks for the
//! default: `1e-6 ×` the diagonal of the mesh bounding box — the scale-free
//! choice, which is what makes `points_on_plane` usable at all on nodes whose
//! coordinates come out of a mesher rather than out of exact arithmetic.
//!
//! The two families read as:
//!
//! - `points_in_*` — inside the closed region, **grown** by `tol`;
//! - `points_on_*` — within `tol` of the region's surface, on either side.
//!
//! # Coordinates
//!
//! The [`CoordinateFrame`](crate::coords::CoordinateFrame) of the mesh decides
//! which space the named shape lives in. Nodes are always tested in the
//! coordinates they are stored in; the frame decides which shapes a call may
//! name.
//!
//! - **Cartesian**, in `dim` dimensions: the shape of that space. In 2-D a
//!   "plane" is a line, a "sphere" a circle, and a "cylinder", whose axis lies
//!   in the plane, the two segments at distance `radius` from that axis. The
//!   circle of a hole or of a shaft is therefore [`points_on_sphere`].
//! - **Axisymmetric**: the mesh is the meridian half-plane `(r, z)` of a body
//!   of revolution, and a node stands for a whole ring of that body. A name
//!   designates a surface of the body, which a ring can lie on only when the
//!   surface is of revolution about the axis `r = 0`. A point that fixes the
//!   shape's axis (a cylinder's or a cone's end, a sphere's or a torus's
//!   centre, a line's point) therefore lies on `r = 0`, and a direction (a
//!   plane's normal, a torus's axis) is `[0, ±1]`. Any other geometry is an
//!   error, whose message names the call that selects the intended surface
//!   when the body has one. In the meridian, the plane `z = c` is the line
//!   `z = c`, a cylinder of radius `R` the segment `r = R`, a cone an oblique
//!   segment, a sphere a half-circle centred on the axis, and a torus the
//!   circle of radius `minor_radius` centred at `(major_radius, zc)`.

use crate::aggregate::Aggregate;
use crate::atoms::NodeId;
use crate::containers::mesh::{Mesh, SubMesh};
use crate::coords::Coords;
use crate::error::{PyrucastError, Result};
use crate::handle::Handle;
use std::collections::HashSet;

// ---------------------------------------------------------------------------
// Public operators — spheres
// ---------------------------------------------------------------------------

/// Nodes **inside** the sphere of centre `center` and radius `radius`.
///
/// Keeps the nodes at a distance `≤ radius + tol` from `center` — the closed
/// ball, grown by the tolerance. In 2-D the "sphere" is a disc, in 1-D a
/// segment: `center` simply has to match the mesh dimension. Under
/// axisymmetric coordinates `center` lies on the axis `r = 0`, and the ball is
/// the half-disc of the meridian centred there.
///
/// See the [module documentation](self) for the shared result layout (one
/// POI1 submesh per input submesh), the meaning of `tol` (`None` ⇒
/// `1e-6 ×` the bounding-box diagonal) and the shapes an axisymmetric mesh
/// accepts.
///
/// Errors if `center`'s length is not the coordinate dimension, if `radius`
/// is negative, if `tol` is negative, or, under axisymmetric coordinates, if
/// `center` is off the axis `r = 0`.
///
/// ```
/// # use pyrucast::aggregate::Aggregate;
/// # use pyrucast::atoms::{ElementType, Node};
/// # use pyrucast::containers::mesh::{Mesh, SubMesh};
/// # use pyrucast::coords::Coords;
/// # use pyrucast::handle::Handle;
/// # use pyrucast::ops::mesh::points;
/// # let coords = Handle::new(Coords::new(3).unwrap());
/// # // Four nodes: the origin, then one on each axis at distance 1.
/// # let n: Vec<Node> = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
/// #     .iter().map(|p| Node::create_in(coords.clone(), p).unwrap()).collect();
/// # let mut sm = SubMesh::new(coords.clone(), ElementType::SEG2);
/// # for i in 1..4 { sm.add_cell(&[n[0].id(), n[i].id()]).unwrap(); }
/// # let mesh = Mesh::from_submesh(sm);
/// // The **closed** ball, grown by the tolerance: all four nodes are in it.
/// // The result is a POI1 mesh: one cell per kept node.
/// let inside = points::points_in_sphere(&mesh, &[0.0, 0.0, 0.0], 1.0, None)?;
/// assert_eq!(inside.cell_count(), 4);
/// // Zero radius: the origin alone.
/// assert_eq!(points::points_in_sphere(&mesh, &[0.0, 0.0, 0.0], 0.0, None)?
///     .cell_count(), 1);
/// # Ok::<(), pyrucast::PyrucastError>(())
/// ```
pub fn points_in_sphere(
    mesh: &Mesh,
    center: &[f64],
    radius: f64,
    tol: Option<f64>,
) -> Result<Mesh> {
    let ctx = Context::new(mesh, tol, "points_in_sphere")?;
    ctx.check_point(center, "center")?;
    ctx.check_on_axis(center, "center", SPHERE_HINT)?;
    ctx.check_radius(radius, "radius")?;
    let tol = ctx.tol;
    Ok(ctx.select(mesh, |x| distance(x, center) <= radius + tol))
}

/// Nodes **on** the sphere of centre `center` and radius `radius`.
///
/// Keeps the nodes whose distance to `center` is within `tol` of `radius` —
/// a spherical shell of thickness `2 tol`, so nodes just inside and just
/// outside both make it. In 2-D this selects a circle. Under axisymmetric
/// coordinates `center` lies on the axis `r = 0`, and the sphere is the
/// half-circle of the meridian centred there.
///
/// See the [module documentation](self) for the shared result layout, the
/// meaning of `tol` and the shapes an axisymmetric mesh accepts.
///
/// Errors if `center`'s length is not the coordinate dimension, if `radius`
/// is negative, if `tol` is negative, or, under axisymmetric coordinates, if
/// `center` is off the axis `r = 0`.
///
/// ```
/// # use pyrucast::aggregate::Aggregate;
/// # use pyrucast::atoms::{ElementType, Node};
/// # use pyrucast::containers::mesh::{Mesh, SubMesh};
/// # use pyrucast::coords::Coords;
/// # use pyrucast::handle::Handle;
/// # use pyrucast::ops::mesh::points;
/// # let coords = Handle::new(Coords::new(3).unwrap());
/// # // Four nodes: the origin, then one on each axis at distance 1.
/// # let n: Vec<Node> = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
/// #     .iter().map(|p| Node::create_in(coords.clone(), p).unwrap()).collect();
/// # let mut sm = SubMesh::new(coords.clone(), ElementType::SEG2);
/// # for i in 1..4 { sm.add_cell(&[n[0].id(), n[i].id()]).unwrap(); }
/// # let mesh = Mesh::from_submesh(sm);
/// // The **surface** alone: the three nodes at distance 1, not the origin.
/// let on = points::points_on_sphere(&mesh, &[0.0, 0.0, 0.0], 1.0, None)?;
/// assert_eq!(on.cell_count(), 3);
/// # Ok::<(), pyrucast::PyrucastError>(())
/// ```
pub fn points_on_sphere(
    mesh: &Mesh,
    center: &[f64],
    radius: f64,
    tol: Option<f64>,
) -> Result<Mesh> {
    let ctx = Context::new(mesh, tol, "points_on_sphere")?;
    ctx.check_point(center, "center")?;
    ctx.check_on_axis(center, "center", SPHERE_HINT)?;
    ctx.check_radius(radius, "radius")?;
    let tol = ctx.tol;
    Ok(ctx.select(mesh, |x| (distance(x, center) - radius).abs() <= tol))
}

// ---------------------------------------------------------------------------
// Public operators — planes
// ---------------------------------------------------------------------------

/// Nodes **on** the plane through `origin` with normal `normal`.
///
/// Keeps the nodes whose signed distance to the plane is at most `tol` in
/// absolute value — a slab of thickness `2 tol` centred on the plane. This
/// is *the* way to grab a boundary face of a box mesh to pin a boundary
/// condition on. `normal` need not be normalized. In 2-D the "plane" is a
/// line, in 3-D a plane: `origin` and `normal` just have to match the mesh
/// dimension. Under axisymmetric coordinates a plane of the body is normal to
/// the axis: `normal` is `[0, ±1]` and the plane is the line `z = c` of the
/// meridian.
///
/// See the [module documentation](self) for the shared result layout, the
/// meaning of `tol` and the shapes an axisymmetric mesh accepts.
///
/// Errors if `origin` or `normal` do not have the coordinate dimension, if
/// `normal` is the zero vector, if `tol` is negative, or, under axisymmetric
/// coordinates, if `normal` is not along the axis.
///
/// ```
/// # use pyrucast::aggregate::Aggregate;
/// # use pyrucast::atoms::{ElementType, Node};
/// # use pyrucast::containers::mesh::{Mesh, SubMesh};
/// # use pyrucast::coords::Coords;
/// # use pyrucast::handle::Handle;
/// # use pyrucast::ops::mesh::points;
/// # let coords = Handle::new(Coords::new(3).unwrap());
/// # // Four nodes: the origin, then one on each axis at distance 1.
/// # let n: Vec<Node> = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
/// #     .iter().map(|p| Node::create_in(coords.clone(), p).unwrap()).collect();
/// # let mut sm = SubMesh::new(coords.clone(), ElementType::SEG2);
/// # for i in 1..4 { sm.add_cell(&[n[0].id(), n[i].id()]).unwrap(); }
/// # let mesh = Mesh::from_submesh(sm);
/// // The plane z = 0: three nodes lie on it.
/// let face = points::points_on_plane(
///     &mesh, &[0.0, 0.0, 0.0], &[0.0, 0.0, 1.0], None)?;
/// assert_eq!(face.cell_count(), 3);
/// # Ok::<(), pyrucast::PyrucastError>(())
/// ```
pub fn points_on_plane(
    mesh: &Mesh,
    origin: &[f64],
    normal: &[f64],
    tol: Option<f64>,
) -> Result<Mesh> {
    let ctx = Context::new(mesh, tol, "points_on_plane")?;
    ctx.check_point(origin, "origin")?;
    let n = ctx.unit_vector(normal, "normal")?;
    ctx.check_axial(&n, "normal", PLANE_HINT)?;
    let tol = ctx.tol;
    Ok(ctx.select(mesh, |x| signed_gap(x, origin, &n).abs() <= tol))
}

/// Nodes **below** the plane through `origin` with normal `normal` — the
/// half-space the normal points *away* from.
///
/// Keeps the nodes whose signed distance `(x − origin) · n̂` is `≤ tol`, so
/// the plane itself is included (and, like everywhere in this module, a `tol`
/// band beyond it). There is no separate `points_above_plane`: flip the
/// normal, `points_below_plane(mesh, o, [-nx, -ny, -nz], tol)` is the other
/// half-space. Under axisymmetric coordinates `normal` is `[0, ±1]`, as for
/// [`points_on_plane`].
///
/// See the [module documentation](self) for the shared result layout, the
/// meaning of `tol` and the shapes an axisymmetric mesh accepts.
///
/// Errors if `origin` or `normal` do not have the coordinate dimension, if
/// `normal` is the zero vector, if `tol` is negative, or, under axisymmetric
/// coordinates, if `normal` is not along the axis.
///
/// ```
/// # use pyrucast::aggregate::Aggregate;
/// # use pyrucast::atoms::{ElementType, Node};
/// # use pyrucast::containers::mesh::{Mesh, SubMesh};
/// # use pyrucast::coords::Coords;
/// # use pyrucast::handle::Handle;
/// # use pyrucast::ops::mesh::points;
/// # let coords = Handle::new(Coords::new(3).unwrap());
/// # // Four nodes: the origin, then one on each axis at distance 1.
/// # let n: Vec<Node> = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
/// #     .iter().map(|p| Node::create_in(coords.clone(), p).unwrap()).collect();
/// # let mut sm = SubMesh::new(coords.clone(), ElementType::SEG2);
/// # for i in 1..4 { sm.add_cell(&[n[0].id(), n[i].id()]).unwrap(); }
/// # let mesh = Mesh::from_submesh(sm);
/// // The half-space **on the side opposite the normal**, plane included.
/// let below = points::points_below_plane(
///     &mesh, &[0.0, 0.0, 0.0], &[0.0, 0.0, 1.0], None)?;
/// assert_eq!(below.cell_count(), 3); // z ≤ 0
/// # Ok::<(), pyrucast::PyrucastError>(())
/// ```
pub fn points_below_plane(
    mesh: &Mesh,
    origin: &[f64],
    normal: &[f64],
    tol: Option<f64>,
) -> Result<Mesh> {
    let ctx = Context::new(mesh, tol, "points_below_plane")?;
    ctx.check_point(origin, "origin")?;
    let n = ctx.unit_vector(normal, "normal")?;
    ctx.check_axial(&n, "normal", HALF_SPACE_HINT)?;
    let tol = ctx.tol;
    Ok(ctx.select(mesh, |x| signed_gap(x, origin, &n) <= tol))
}

// ---------------------------------------------------------------------------
// Public operators — line
// ---------------------------------------------------------------------------

/// Nodes **on** the (infinite) line through `a` and `b`.
///
/// Keeps the nodes at a distance `≤ tol` from the line — a cylinder of radius
/// `tol` about it, unbounded in both directions. For a *bounded* selection
/// use [`points_in_cylinder`] with a small radius: it clips the axial extent
/// to the `a → b` segment. Under axisymmetric coordinates the only line of the
/// body is the axis itself: `a` and `b` lie on `r = 0`.
///
/// See the [module documentation](self) for the shared result layout, the
/// meaning of `tol` and the shapes an axisymmetric mesh accepts.
///
/// Errors if `a` or `b` do not have the coordinate dimension, if they
/// coincide (no direction), if `tol` is negative, or, under axisymmetric
/// coordinates, if `a` or `b` is off the axis `r = 0`.
///
/// ```
/// # use pyrucast::aggregate::Aggregate;
/// # use pyrucast::atoms::{ElementType, Node};
/// # use pyrucast::containers::mesh::{Mesh, SubMesh};
/// # use pyrucast::coords::Coords;
/// # use pyrucast::handle::Handle;
/// # use pyrucast::ops::mesh::points;
/// # let coords = Handle::new(Coords::new(3).unwrap());
/// # // Four nodes: the origin, then one on each axis at distance 1.
/// # let n: Vec<Node> = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
/// #     .iter().map(|p| Node::create_in(coords.clone(), p).unwrap()).collect();
/// # let mut sm = SubMesh::new(coords.clone(), ElementType::SEG2);
/// # for i in 1..4 { sm.add_cell(&[n[0].id(), n[i].id()]).unwrap(); }
/// # let mesh = Mesh::from_submesh(sm);
/// // The x axis, a **whole line** and not a segment: the origin and (1,0,0).
/// let x_axis = points::points_on_line(&mesh, &[0.0, 0.0, 0.0], &[1.0, 0.0, 0.0], None)?;
/// assert_eq!(x_axis.cell_count(), 2);
/// # Ok::<(), pyrucast::PyrucastError>(())
/// ```
pub fn points_on_line(mesh: &Mesh, a: &[f64], b: &[f64], tol: Option<f64>) -> Result<Mesh> {
    let ctx = Context::new(mesh, tol, "points_on_line")?;
    ctx.check_point(a, "a")?;
    ctx.check_point(b, "b")?;
    ctx.check_on_axis(a, "a", LINE_HINT)?;
    ctx.check_on_axis(b, "b", LINE_HINT)?;
    let axis = ctx.axis(a, b, "a", "b")?;
    let tol = ctx.tol;
    Ok(ctx.select(mesh, |x| axis.radius_at(x).1 <= tol))
}

// ---------------------------------------------------------------------------
// Public operators — cylinders
// ---------------------------------------------------------------------------

/// Nodes **inside** the finite cylinder of axis `base → top` and radius
/// `radius`.
///
/// The cylinder is **capped**: a node is kept when it is within `radius + tol`
/// of the axis *and* its axial coordinate lies between the two end sections
/// (again with a `tol` margin). Use [`points_on_line`] instead for an
/// unbounded selection about the same axis. In 2-D the axis lies in the
/// plane, so the cylinder is the band between two segments; the disc of a
/// hole or of a shaft is [`points_in_sphere`]. Under axisymmetric coordinates
/// `base` and `top` lie on the axis `r = 0`, and the cylinder is the rectangle
/// `r ≤ radius` of the meridian.
///
/// See the [module documentation](self) for the shared result layout, the
/// meaning of `tol` and the shapes an axisymmetric mesh accepts.
///
/// Errors if `base` or `top` do not have the coordinate dimension, if they
/// coincide (zero-length axis), if `radius` is negative, if `tol` is
/// negative, or, under axisymmetric coordinates, if `base` or `top` is off
/// the axis `r = 0`.
///
/// ```
/// # use pyrucast::aggregate::Aggregate;
/// # use pyrucast::atoms::{ElementType, Node};
/// # use pyrucast::containers::mesh::{Mesh, SubMesh};
/// # use pyrucast::coords::Coords;
/// # use pyrucast::handle::Handle;
/// # use pyrucast::ops::mesh::points;
/// # let coords = Handle::new(Coords::new(3).unwrap());
/// # // Four nodes: the origin, then one on each axis at distance 1.
/// # let n: Vec<Node> = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
/// #     .iter().map(|p| Node::create_in(coords.clone(), p).unwrap()).collect();
/// # let mut sm = SubMesh::new(coords.clone(), ElementType::SEG2);
/// # for i in 1..4 { sm.add_cell(&[n[0].id(), n[i].id()]).unwrap(); }
/// # let mesh = Mesh::from_submesh(sm);
/// // A cylinder about the z axis, from the origin to (0,0,1), radius 0.5:
/// // it holds the two nodes on the axis, not those at distance 1.
/// let cyl = points::points_in_cylinder(
///     &mesh, &[0.0, 0.0, 0.0], &[0.0, 0.0, 1.0], 0.5, None)?;
/// assert_eq!(cyl.cell_count(), 2);
/// # Ok::<(), pyrucast::PyrucastError>(())
/// ```
pub fn points_in_cylinder(
    mesh: &Mesh,
    base: &[f64],
    top: &[f64],
    radius: f64,
    tol: Option<f64>,
) -> Result<Mesh> {
    let ctx = Context::new(mesh, tol, "points_in_cylinder")?;
    ctx.check_point(base, "base")?;
    ctx.check_point(top, "top")?;
    ctx.check_on_axis(base, "base", CYLINDER_HINT)?;
    ctx.check_on_axis(top, "top", CYLINDER_HINT)?;
    ctx.check_radius(radius, "radius")?;
    let axis = ctx.axis(base, top, "base", "top")?;
    let tol = ctx.tol;
    let span = -tol..=axis.length + tol;
    Ok(ctx.select(mesh, |x| {
        let (t, rho) = axis.radius_at(x);
        span.contains(&t) && rho <= radius + tol
    }))
}

/// Nodes **on** the lateral surface of the finite cylinder of axis
/// `base → top` and radius `radius`.
///
/// Keeps the nodes within `tol` of the *tube* — distance to the axis within
/// `tol` of `radius` — whose axial coordinate lies between the two end
/// sections. The end **discs are not part of the selection**: they are two
/// flat faces, and [`points_on_plane`] cuts those. This is the usual way to
/// grab the bore of a tube or the outside of a shaft. In 2-D the axis lies in
/// the plane, so the tube is two segments at distance `radius` from it; the
/// circle of a hole or of a shaft is [`points_on_sphere`]. Under axisymmetric
/// coordinates `base` and `top` lie on the axis `r = 0`, and the tube is the
/// segment `r = radius` of the meridian.
///
/// See the [module documentation](self) for the shared result layout, the
/// meaning of `tol` and the shapes an axisymmetric mesh accepts.
///
/// Errors if `base` or `top` do not have the coordinate dimension, if they
/// coincide (zero-length axis), if `radius` is negative, if `tol` is
/// negative, or, under axisymmetric coordinates, if `base` or `top` is off
/// the axis `r = 0`.
///
/// ```
/// # use pyrucast::aggregate::Aggregate;
/// # use pyrucast::atoms::{ElementType, Node};
/// # use pyrucast::containers::mesh::{Mesh, SubMesh};
/// # use pyrucast::coords::Coords;
/// # use pyrucast::handle::Handle;
/// # use pyrucast::ops::mesh::points;
/// # let coords = Handle::new(Coords::new(3).unwrap());
/// # // Four nodes: the origin, then one on each axis at distance 1.
/// # let n: Vec<Node> = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
/// #     .iter().map(|p| Node::create_in(coords.clone(), p).unwrap()).collect();
/// # let mut sm = SubMesh::new(coords.clone(), ElementType::SEG2);
/// # for i in 1..4 { sm.add_cell(&[n[0].id(), n[i].id()]).unwrap(); }
/// # let mesh = Mesh::from_submesh(sm);
/// // The **wall** alone: (1,0,0) and (0,1,0), at distance 1 from the z axis
/// // and on the end section z = 0, which the selection includes.
/// let wall = points::points_on_cylinder(
///     &mesh, &[0.0, 0.0, 0.0], &[0.0, 0.0, 1.0], 1.0, None)?;
/// assert_eq!(wall.cell_count(), 2);
/// # Ok::<(), pyrucast::PyrucastError>(())
/// ```
pub fn points_on_cylinder(
    mesh: &Mesh,
    base: &[f64],
    top: &[f64],
    radius: f64,
    tol: Option<f64>,
) -> Result<Mesh> {
    let ctx = Context::new(mesh, tol, "points_on_cylinder")?;
    ctx.check_point(base, "base")?;
    ctx.check_point(top, "top")?;
    ctx.check_on_axis(base, "base", CYLINDER_HINT)?;
    ctx.check_on_axis(top, "top", CYLINDER_HINT)?;
    ctx.check_radius(radius, "radius")?;
    let axis = ctx.axis(base, top, "base", "top")?;
    let tol = ctx.tol;
    let span = -tol..=axis.length + tol;
    Ok(ctx.select(mesh, |x| {
        let (t, rho) = axis.radius_at(x);
        span.contains(&t) && (rho - radius).abs() <= tol
    }))
}

// ---------------------------------------------------------------------------
// Public operators — cones
// ---------------------------------------------------------------------------

/// Nodes **inside** the cone of axis `base → top`, radius `base_radius` at
/// `base` and `top_radius` at `top`.
///
/// The shape is a **truncated cone** (a frustum), which covers the two
/// degenerate cases people actually mean by "cone": `top_radius = 0` gives a
/// true cone whose apex is `top`, and `top_radius = base_radius` gives a
/// cylinder. It is capped like [`points_in_cylinder`]: a node is kept when
/// its distance to the axis is at most the local radius (grown by `tol`) and
/// its axial coordinate lies between the two end sections. Under axisymmetric
/// coordinates `base` and `top` lie on the axis `r = 0`, and the cone is the
/// region of the meridian between the axis and the segment from
/// `(base_radius, z_base)` to `(top_radius, z_top)`.
///
/// See the [module documentation](self) for the shared result layout, the
/// meaning of `tol` and the shapes an axisymmetric mesh accepts.
///
/// Errors if `base` or `top` do not have the coordinate dimension, if they
/// coincide, if either radius is negative, if `tol` is negative, or, under
/// axisymmetric coordinates, if `base` or `top` is off the axis `r = 0`.
///
/// ```
/// # use pyrucast::aggregate::Aggregate;
/// # use pyrucast::atoms::{ElementType, Node};
/// # use pyrucast::containers::mesh::{Mesh, SubMesh};
/// # use pyrucast::coords::Coords;
/// # use pyrucast::handle::Handle;
/// # use pyrucast::ops::mesh::points;
/// # let coords = Handle::new(Coords::new(3).unwrap());
/// # // Four nodes: the origin, then one on each axis at distance 1.
/// # let n: Vec<Node> = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
/// #     .iter().map(|p| Node::create_in(coords.clone(), p).unwrap()).collect();
/// # let mut sm = SubMesh::new(coords.clone(), ElementType::SEG2);
/// # for i in 1..4 { sm.add_cell(&[n[0].id(), n[i].id()]).unwrap(); }
/// # let mesh = Mesh::from_submesh(sm);
/// // Radius 1 at the base and 0 at the top: a true cone, whose apex is (0,0,1).
/// let cone = points::points_in_cone(
///     &mesh, &[0.0, 0.0, 0.0], &[0.0, 0.0, 1.0], 1.0, 0.0, None)?;
/// // The three nodes of the z = 0 plane (inside the base disc) **and** the apex.
/// assert_eq!(cone.cell_count(), 4);
/// # Ok::<(), pyrucast::PyrucastError>(())
/// ```
pub fn points_in_cone(
    mesh: &Mesh,
    base: &[f64],
    top: &[f64],
    base_radius: f64,
    top_radius: f64,
    tol: Option<f64>,
) -> Result<Mesh> {
    let ctx = Context::new(mesh, tol, "points_in_cone")?;
    ctx.check_point(base, "base")?;
    ctx.check_point(top, "top")?;
    ctx.check_on_axis(base, "base", CONE_HINT)?;
    ctx.check_on_axis(top, "top", CONE_HINT)?;
    ctx.check_radius(base_radius, "base_radius")?;
    ctx.check_radius(top_radius, "top_radius")?;
    let axis = ctx.axis(base, top, "base", "top")?;
    let tol = ctx.tol;
    let span = -tol..=axis.length + tol;
    Ok(ctx.select(mesh, |x| {
        let (t, rho) = axis.radius_at(x);
        // The radius at `t`, held at its end value past each end section, so
        // the `tol` margins see a flat extension rather than a radius running
        // past the apex.
        let local = base_radius + (top_radius - base_radius) * (t / axis.length).clamp(0.0, 1.0);
        span.contains(&t) && rho <= local + tol
    }))
}

/// Nodes **on** the lateral surface of the cone of axis `base → top`, radius
/// `base_radius` at `base` and `top_radius` at `top`.
///
/// Keeps the nodes within `tol` of the slanted surface — the distance is the
/// **perpendicular** one, not the radial one, so the band stays `tol` wide
/// however steep the cone is — and whose axial coordinate lies between the
/// two end sections. As for [`points_on_cylinder`] the end discs are not part
/// of the selection. Under axisymmetric coordinates `base` and `top` lie on
/// the axis `r = 0`, and the surface is the segment from
/// `(base_radius, z_base)` to `(top_radius, z_top)` of the meridian.
///
/// See the [module documentation](self) for the shared result layout, the
/// meaning of `tol` and the shapes an axisymmetric mesh accepts.
///
/// Errors if `base` or `top` do not have the coordinate dimension, if they
/// coincide, if either radius is negative, if `tol` is negative, or, under
/// axisymmetric coordinates, if `base` or `top` is off the axis `r = 0`.
///
/// ```
/// # use pyrucast::aggregate::Aggregate;
/// # use pyrucast::atoms::{ElementType, Node};
/// # use pyrucast::containers::mesh::{Mesh, SubMesh};
/// # use pyrucast::coords::Coords;
/// # use pyrucast::handle::Handle;
/// # use pyrucast::ops::mesh::points;
/// # let coords = Handle::new(Coords::new(3).unwrap());
/// # // Four nodes: the origin, then one on each axis at distance 1.
/// # let n: Vec<Node> = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
/// #     .iter().map(|p| Node::create_in(coords.clone(), p).unwrap()).collect();
/// # let mut sm = SubMesh::new(coords.clone(), ElementType::SEG2);
/// # for i in 1..4 { sm.add_cell(&[n[0].id(), n[i].id()]).unwrap(); }
/// # let mesh = Mesh::from_submesh(sm);
/// let lateral = points::points_on_cone(
///     &mesh, &[0.0, 0.0, 0.0], &[0.0, 0.0, 1.0], 1.0, 0.0, None)?;
/// // The lateral surface alone: the two nodes on the base circle and the
/// // apex, not the centre of the base.
/// assert_eq!(lateral.cell_count(), 3);
/// # Ok::<(), pyrucast::PyrucastError>(())
/// ```
pub fn points_on_cone(
    mesh: &Mesh,
    base: &[f64],
    top: &[f64],
    base_radius: f64,
    top_radius: f64,
    tol: Option<f64>,
) -> Result<Mesh> {
    let ctx = Context::new(mesh, tol, "points_on_cone")?;
    ctx.check_point(base, "base")?;
    ctx.check_point(top, "top")?;
    ctx.check_on_axis(base, "base", CONE_HINT)?;
    ctx.check_on_axis(top, "top", CONE_HINT)?;
    ctx.check_radius(base_radius, "base_radius")?;
    ctx.check_radius(top_radius, "top_radius")?;
    let axis = ctx.axis(base, top, "base", "top")?;
    let tol = ctx.tol;
    // The surface is slanted: a radial gap of `g` is a perpendicular distance
    // of `g / √(1 + k²)`, with `k` the radius growth per unit length.
    let k = (top_radius - base_radius) / axis.length;
    let band = tol * (1.0 + k * k).sqrt();
    let span = -tol..=axis.length + tol;
    Ok(ctx.select(mesh, |x| {
        let (t, rho) = axis.radius_at(x);
        // The radius at `t`, held at its end value as in `points_in_cone`.
        let local = base_radius + (top_radius - base_radius) * (t / axis.length).clamp(0.0, 1.0);
        span.contains(&t) && (rho - local).abs() <= band
    }))
}

// ---------------------------------------------------------------------------
// Public operators — tori
// ---------------------------------------------------------------------------

/// Nodes **inside** the torus of centre `center`, axis `axis`, major radius
/// `major_radius` and minor radius `minor_radius`.
///
/// The torus has a **circular section**: it is the set of points at a
/// distance `≤ minor_radius` from the *directrix*, the circle of radius
/// `major_radius` drawn around `center` in the plane normal to `axis`. This
/// operator keeps the nodes inside that tube, grown by `tol` — the natural
/// way to select the material around a fillet or a rounded groove. `axis`
/// need not be normalized.
///
/// **3-D or axisymmetric**: a torus needs an axis out of the plane of a
/// Cartesian 2-D mesh. Under axisymmetric coordinates the torus turns about
/// the axis of revolution — `center` is `[0, zc]` and `axis` is `[0, ±1]` —
/// and its section is the disc of radius `minor_radius` centred at
/// `(major_radius, zc)` of the meridian.
///
/// See the [module documentation](self) for the shared result layout, the
/// meaning of `tol` and the shapes an axisymmetric mesh accepts.
///
/// Errors if the mesh is neither 3-D nor axisymmetric, if `center` or `axis`
/// do not have the coordinate dimension, if `axis` is the zero vector, if
/// either radius is negative, if `tol` is negative, or, under axisymmetric
/// coordinates, if `center` is off the axis `r = 0` or `axis` is not along it.
///
/// ```
/// # use pyrucast::aggregate::Aggregate;
/// # use pyrucast::atoms::{ElementType, Node};
/// # use pyrucast::containers::mesh::{Mesh, SubMesh};
/// # use pyrucast::coords::Coords;
/// # use pyrucast::handle::Handle;
/// # use pyrucast::ops::mesh::points;
/// # let coords = Handle::new(Coords::new(3).unwrap());
/// # // Four nodes: the origin, then one on each axis at distance 1.
/// # let n: Vec<Node> = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
/// #     .iter().map(|p| Node::create_in(coords.clone(), p).unwrap()).collect();
/// # let mut sm = SubMesh::new(coords.clone(), ElementType::SEG2);
/// # for i in 1..4 { sm.add_cell(&[n[0].id(), n[i].id()]).unwrap(); }
/// # let mesh = Mesh::from_submesh(sm);
/// // A torus about the z axis, major radius 1, minor radius 0.25: it catches
/// // the two nodes of the z = 0 plane that are at distance 1 from the axis.
/// let torus = points::points_in_torus(
///     &mesh, &[0.0, 0.0, 0.0], &[0.0, 0.0, 1.0], 1.0, 0.25, None)?;
/// assert_eq!(torus.cell_count(), 2);
/// # Ok::<(), pyrucast::PyrucastError>(())
/// ```
pub fn points_in_torus(
    mesh: &Mesh,
    center: &[f64],
    axis: &[f64],
    major_radius: f64,
    minor_radius: f64,
    tol: Option<f64>,
) -> Result<Mesh> {
    let ctx = Context::new(mesh, tol, "points_in_torus")?;
    let torus = ctx.torus(center, axis, major_radius, minor_radius)?;
    let tol = ctx.tol;
    Ok(ctx.select(mesh, |x| torus.gap(x) <= minor_radius + tol))
}

/// Nodes **on** the torus of centre `center`, axis `axis`, major radius
/// `major_radius` and minor radius `minor_radius`.
///
/// Keeps the nodes within `tol` of the tube's surface — those at a distance
/// from the directrix circle (see [`points_in_torus`]) within `tol` of
/// `minor_radius`. The torus being closed, there is no cap to worry about
/// here, unlike the cylinder and the cone.
///
/// **3-D or axisymmetric**, same as [`points_in_torus`]: under axisymmetric
/// coordinates the surface is the circle of radius `minor_radius` centred at
/// `(major_radius, zc)` of the meridian.
///
/// See the [module documentation](self) for the shared result layout, the
/// meaning of `tol` and the shapes an axisymmetric mesh accepts.
///
/// Errors if the mesh is neither 3-D nor axisymmetric, if `center` or `axis`
/// do not have the coordinate dimension, if `axis` is the zero vector, if
/// either radius is negative, if `tol` is negative, or, under axisymmetric
/// coordinates, if `center` is off the axis `r = 0` or `axis` is not along it.
///
/// ```
/// # use pyrucast::aggregate::Aggregate;
/// # use pyrucast::atoms::{ElementType, Node};
/// # use pyrucast::containers::mesh::{Mesh, SubMesh};
/// # use pyrucast::coords::Coords;
/// # use pyrucast::handle::Handle;
/// # use pyrucast::ops::mesh::points;
/// # let coords = Handle::new(Coords::new(3).unwrap());
/// # // Four nodes: the origin, then one on each axis at distance 1.
/// # let n: Vec<Node> = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
/// #     .iter().map(|p| Node::create_in(coords.clone(), p).unwrap()).collect();
/// # let mut sm = SubMesh::new(coords.clone(), ElementType::SEG2);
/// # for i in 1..4 { sm.add_cell(&[n[0].id(), n[i].id()]).unwrap(); }
/// # let mesh = Mesh::from_submesh(sm);
/// // Minor radius 0: the surface shrinks to the directrix, the circle of
/// // radius 1 in the plane z = 0, which holds (1,0,0) and (0,1,0).
/// let surface = points::points_on_torus(
///     &mesh, &[0.0, 0.0, 0.0], &[0.0, 0.0, 1.0], 1.0, 0.0, None)?;
/// assert_eq!(surface.cell_count(), 2);
/// # Ok::<(), pyrucast::PyrucastError>(())
/// ```
pub fn points_on_torus(
    mesh: &Mesh,
    center: &[f64],
    axis: &[f64],
    major_radius: f64,
    minor_radius: f64,
    tol: Option<f64>,
) -> Result<Mesh> {
    let ctx = Context::new(mesh, tol, "points_on_torus")?;
    let torus = ctx.torus(center, axis, major_radius, minor_radius)?;
    let tol = ctx.tol;
    Ok(ctx.select(mesh, |x| (torus.gap(x) - minor_radius).abs() <= tol))
}

// ---------------------------------------------------------------------------
// Shared engine
// ---------------------------------------------------------------------------

/// Largest radial component a unit direction may keep and still count as the
/// axis of revolution: a normal computed rather than typed, such as
/// `[6e-17, 1]`, is accepted.
const AXIAL_TOL: f64 = 1e-12;

// What each refusal under axisymmetric coordinates tells the caller: the call
// that selects the surface they most likely meant, or why there is none.
const PLANE_HINT: &str = "the line r = r0 of the meridian is the cylinder \
     points_on_cylinder(mesh, [0, z0], [0, z1], r0)";
const HALF_SPACE_HINT: &str = "the side r ≤ r0 of the meridian is the cylinder \
     points_in_cylinder(mesh, [0, z0], [0, z1], r0)";
const LINE_HINT: &str = "a line of the meridian off the axis turns into a plane, \
     a cylinder or a cone: points_on_plane, points_on_cylinder or points_on_cone";
const SPHERE_HINT: &str = "a circle of the meridian off the axis turns into a \
     torus: points_on_torus";
const CYLINDER_HINT: &str = "a cylinder of the body turns about the axis of revolution";
const CONE_HINT: &str = "a cone of the body turns about the axis of revolution";
const TORUS_HINT: &str = "a torus of the body turns about the axis of revolution";

/// What every operator of this module needs before it can test a node: the
/// mesh dimension (to validate the geometry arguments), the resolved
/// tolerance, the operator name (to prefix its error messages), and whether
/// the mesh is the meridian of a body of revolution.
struct Context {
    dim: usize,
    tol: f64,
    op: &'static str,
    /// Whether the nodes live in the meridian half-plane `(r, z)`: a node then
    /// stands for a ring, and a shape is accepted only when it is of
    /// revolution about the axis `r = 0`.
    axisymmetric: bool,
}

impl Context {
    /// Read the dimension and the frame off the mesh and resolve `tol`
    /// (`None` ⇒ [`default_tol`]).
    ///
    /// An empty mesh has no `Coords`, hence no dimension and no frame: `dim`
    /// is 0 and `axisymmetric` false, so the checks against them pass —
    /// [`Self::select`] has nothing to select from anyway.
    fn new(mesh: &Mesh, tol: Option<f64>, op: &'static str) -> Result<Self> {
        if let Some(t) = tol
            && (t < 0.0 || t.is_nan())
        {
            return Err(PyrucastError::Message(format!(
                "{op}: tol must be ≥ 0, got {t}"
            )));
        }
        let Some(first) = mesh.items().first() else {
            return Ok(Self {
                dim: 0,
                tol: tol.unwrap_or(0.0),
                op,
                axisymmetric: false,
            });
        };
        let coords = first.read().coords();
        let c = coords.read();
        Ok(Self {
            dim: c.dim() as usize,
            tol: tol.unwrap_or_else(|| default_tol(mesh, &c)),
            op,
            axisymmetric: c.is_axisymmetric(),
        })
    }

    fn check_point(&self, p: &[f64], name: &str) -> Result<()> {
        if self.dim != 0 && p.len() != self.dim {
            return Err(PyrucastError::Message(format!(
                "{}: {name} has {} coordinates, mesh is {}-D",
                self.op,
                p.len(),
                self.dim
            )));
        }
        Ok(())
    }

    fn check_radius(&self, r: f64, name: &str) -> Result<()> {
        if r < 0.0 || r.is_nan() {
            return Err(PyrucastError::Message(format!(
                "{}: {name} must be ≥ 0, got {r}",
                self.op
            )));
        }
        Ok(())
    }

    /// Under axisymmetric coordinates, a point that fixes a shape's axis (a
    /// cylinder's or a cone's end, a sphere's or a torus's centre, a line's
    /// point) must lie on the axis `r = 0`: off it, the revolved shape is not
    /// the one the operator names. `hint` tells the caller what to call.
    fn check_on_axis(&self, p: &[f64], name: &str, hint: &str) -> Result<()> {
        if self.axisymmetric && p[0].abs() > self.tol {
            return Err(PyrucastError::Message(format!(
                "{}: under axisymmetric coordinates {name} must lie on the axis r = 0, \
                 got r = {}; {hint}",
                self.op, p[0]
            )));
        }
        Ok(())
    }

    /// Under axisymmetric coordinates, a unit direction (a plane's normal, a
    /// torus's axis) must be the axis of revolution `[0, ±1]`. `hint` tells
    /// the caller what to call.
    fn check_axial(&self, unit: &[f64], name: &str, hint: &str) -> Result<()> {
        if self.axisymmetric && unit[0].abs() > AXIAL_TOL {
            return Err(PyrucastError::Message(format!(
                "{}: under axisymmetric coordinates {name} must be along the axis of \
                 revolution, [0, ±1], got {unit:?}; {hint}",
                self.op
            )));
        }
        Ok(())
    }

    /// Validate a direction vector and return it normalized.
    fn unit_vector(&self, v: &[f64], name: &str) -> Result<Vec<f64>> {
        self.check_point(v, name)?;
        let n = v.iter().map(|c| c * c).sum::<f64>().sqrt();
        if n == 0.0 {
            return Err(PyrucastError::Message(format!(
                "{}: {name} must not be the zero vector",
                self.op
            )));
        }
        Ok(v.iter().map(|c| c / n).collect())
    }

    /// Validate a two-point axis and return it in the form the predicates use.
    fn axis(&self, a: &[f64], b: &[f64], a_name: &str, b_name: &str) -> Result<Axis> {
        let delta: Vec<f64> = b.iter().zip(a).map(|(bi, ai)| bi - ai).collect();
        let length = delta.iter().map(|c| c * c).sum::<f64>().sqrt();
        if length == 0.0 {
            return Err(PyrucastError::Message(format!(
                "{}: {a_name} and {b_name} must not coincide (zero-length axis)",
                self.op
            )));
        }
        Ok(Axis {
            origin: a.to_vec(),
            direction: delta.iter().map(|c| c / length).collect(),
            length,
        })
    }

    /// Validate the torus arguments (3-D, or axisymmetric about the axis) and
    /// return the tested shape.
    ///
    /// The same [`Torus::gap`] serves both: in the meridian, with `center` on
    /// the axis and `axis = [0, ±1]`, it is the distance to the point
    /// `(major_radius, zc)`.
    fn torus(&self, center: &[f64], axis: &[f64], major: f64, minor: f64) -> Result<Torus> {
        if self.dim != 0 && self.dim != 3 && !self.axisymmetric {
            return Err(PyrucastError::Message(format!(
                "{}: a torus needs a 3-D or an axisymmetric mesh, this one is {}-D",
                self.op, self.dim
            )));
        }
        self.check_point(center, "center")?;
        self.check_on_axis(center, "center", TORUS_HINT)?;
        self.check_radius(major, "major_radius")?;
        self.check_radius(minor, "minor_radius")?;
        let axis = self.unit_vector(axis, "axis")?;
        self.check_axial(&axis, "axis", TORUS_HINT)?;
        Ok(Torus {
            center: center.to_vec(),
            axis,
            major,
        })
    }

    /// Keep the nodes of every submesh that satisfy `keep`, as POI1.
    ///
    /// One output submesh per input submesh, in the same order, holding the
    /// selected nodes **de-duplicated in order of first appearance** — the
    /// ordering [`SubMesh::to_poi1`] uses, so a full selection reproduces
    /// [`to_poi1`](fn@super::to_poi1) node for node. A submesh with no
    /// selected node yields an empty POI1 submesh rather than disappearing:
    /// the caller can index the result alongside the source.
    fn select(&self, mesh: &Mesh, keep: impl Fn(&[f64]) -> bool) -> Mesh {
        let mut out = Mesh::empty();
        for sm in mesh {
            // Snapshot the node list, then release the submesh guard: building
            // the POI1 increfs in `Coords`, which takes a write lock, and no
            // long-lived read guard may straddle that.
            let (coords, nodes) = {
                let s = sm.read();
                let conn = s.connectivity();
                let mut known: HashSet<NodeId> = HashSet::with_capacity(conn.len());
                let unique: Vec<NodeId> = conn
                    .iter()
                    .copied()
                    .filter(|&nid| known.insert(nid))
                    .collect();
                (s.coords(), unique)
            };
            // The ids come from a connectivity, so they name live nodes: each
            // was checked when its cell was added, and no node is ever removed.
            let kept: Vec<NodeId> = {
                let c = coords.read();
                nodes
                    .into_iter()
                    .filter(|&nid| keep(c.position_alive(nid)))
                    .collect()
            };
            // Neither step can refuse: a POI1 cell holds one node, the ids are
            // live, and every zone of `mesh` shares the `Coords` of `out`.
            let poi1 =
                SubMesh::poi1_from_node_ids(coords, &kept).expect("live ids make a POI1 zone");
            out.add_sub(Handle::new(poi1))
                .expect("the zones of one mesh share their Coords");
        }
        out
    }
}

/// An axis given by two points: the predicates need the origin, the unit
/// direction and the length (to clip the axial extent and to taper a cone).
struct Axis {
    origin: Vec<f64>,
    direction: Vec<f64>,
    length: f64,
}

impl Axis {
    /// Axial coordinate of `x` (0 at the origin, `length` at the far end) and
    /// its distance to the axis.
    fn radius_at(&self, x: &[f64]) -> (f64, f64) {
        let t: f64 = x
            .iter()
            .zip(&self.origin)
            .zip(&self.direction)
            .map(|((xi, oi), di)| (xi - oi) * di)
            .sum();
        let rho2: f64 = x
            .iter()
            .zip(&self.origin)
            .zip(&self.direction)
            .map(|((xi, oi), di)| {
                let perp = (xi - oi) - t * di;
                perp * perp
            })
            .sum();
        (t, rho2.sqrt())
    }
}

/// A torus by its centre, its (unit) axis and its major radius — the minor
/// radius is what the predicates compare [`Torus::gap`] against, so it stays
/// outside.
struct Torus {
    center: Vec<f64>,
    axis: Vec<f64>,
    major: f64,
}

impl Torus {
    /// Distance from `x` to the directrix circle — the tube's centre line.
    fn gap(&self, x: &[f64]) -> f64 {
        let z: f64 = x
            .iter()
            .zip(&self.center)
            .zip(&self.axis)
            .map(|((xi, ci), ai)| (xi - ci) * ai)
            .sum();
        let rho2: f64 = x
            .iter()
            .zip(&self.center)
            .zip(&self.axis)
            .map(|((xi, ci), ai)| {
                let radial = (xi - ci) - z * ai;
                radial * radial
            })
            .sum();
        let in_plane = rho2.sqrt() - self.major;
        (in_plane * in_plane + z * z).sqrt()
    }
}

/// Euclidean distance between two points of the same dimension.
fn distance(x: &[f64], p: &[f64]) -> f64 {
    x.iter()
        .zip(p)
        .map(|(a, b)| (a - b) * (a - b))
        .sum::<f64>()
        .sqrt()
}

/// Signed distance from `x` to the plane `(origin, unit normal)`.
fn signed_gap(x: &[f64], origin: &[f64], normal: &[f64]) -> f64 {
    x.iter()
        .zip(origin)
        .zip(normal)
        .map(|((xi, oi), ni)| (xi - oi) * ni)
        .sum()
}

/// Default geometric precision: `1e-6 ×` the diagonal of the mesh bounding
/// box.
///
/// Tying the tolerance to the model's own size is what makes the operators
/// scale-free — the same call works on a millimetre bracket and on a
/// kilometre dam. A mesh whose nodes are all coincident has no scale to speak
/// of and gets an exact test (`0`). `c` is the mesh's `Coords`, read.
fn default_tol(mesh: &Mesh, c: &Coords) -> f64 {
    let dim = c.dim() as usize;
    let mut lo = vec![f64::INFINITY; dim];
    let mut hi = vec![f64::NEG_INFINITY; dim];
    for sm in mesh {
        let s = sm.read();
        // Ids of a connectivity name live nodes, as in `Context::select`.
        for &nid in s.connectivity() {
            for (k, &v) in c.position_alive(nid).iter().enumerate() {
                lo[k] = lo[k].min(v);
                hi[k] = hi[k].max(v);
            }
        }
    }
    let diagonal = lo
        .iter()
        .zip(&hi)
        .map(|(l, h)| {
            let d = h - l;
            if d.is_finite() {
                d * d
            } else {
                0.0 // no node at all: nothing to scale to.
            }
        })
        .sum::<f64>()
        .sqrt();
    1e-6 * diagonal
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::atoms::{ElementType, Node};
    use crate::coords::Coords;
    use crate::handle::Handle;

    /// A 3×3 grid of POI1 nodes over [0, 2]², one node per integer pair, as a
    /// single-submesh mesh in `coords`, whose dimension is 2 (in a meridian
    /// half-plane, `x` is `r` and `y` is `z`). Returns the mesh and the node
    /// ids row by row (`y` slowest).
    fn grid(coords: Coords) -> (Mesh, Vec<NodeId>) {
        let coords = Handle::new(coords);
        let mut mesh = Mesh::from_submesh(SubMesh::new(coords.clone(), ElementType::POI1));
        let mut ids = Vec::new();
        for j in 0..3 {
            for i in 0..3 {
                let n = Node::create_in(coords.clone(), &[i as f64, j as f64]).unwrap();
                mesh.add_cell(&[n.id()]).unwrap();
                ids.push(n.id());
            }
        }
        (mesh, ids)
    }

    /// The node ids of a single-submesh POI1 selection, in order.
    fn selected(mesh: &Mesh) -> Vec<NodeId> {
        let s = mesh.items()[0].read();
        s.connectivity().to_vec()
    }

    #[test]
    fn sphere_selects_disc_then_circle() {
        let (mesh, n) = grid(Coords::new(2).unwrap());

        // Disc of radius 1 about the centre (1, 1): the centre and its four
        // edge neighbours; the corners are at √2.
        let inside = points_in_sphere(&mesh, &[1.0, 1.0], 1.0, None).unwrap();
        assert_eq!(selected(&inside), vec![n[1], n[3], n[4], n[5], n[7]]);

        // The circle itself drops the centre.
        let on = points_on_sphere(&mesh, &[1.0, 1.0], 1.0, None).unwrap();
        assert_eq!(selected(&on), vec![n[1], n[3], n[5], n[7]]);

        // Radius √2 on the circle picks the four corners instead.
        let corners = points_on_sphere(&mesh, &[1.0, 1.0], 2f64.sqrt(), None).unwrap();
        assert_eq!(selected(&corners), vec![n[0], n[2], n[6], n[8]]);
    }

    #[test]
    fn plane_cuts_a_row_and_a_half_space() {
        let (mesh, n) = grid(Coords::new(2).unwrap());

        // The line y = 1, normal +y: the middle row.
        let on = points_on_plane(&mesh, &[0.0, 1.0], &[0.0, 1.0], None).unwrap();
        assert_eq!(selected(&on), vec![n[3], n[4], n[5]]);

        // Below it: the middle row and the one under it. The normal need not
        // be normalized.
        let below = points_below_plane(&mesh, &[0.0, 1.0], &[0.0, 7.0], None).unwrap();
        assert_eq!(selected(&below), vec![n[0], n[1], n[2], n[3], n[4], n[5]]);

        // Flipping the normal gives the complementary half-space.
        let above = points_below_plane(&mesh, &[0.0, 1.0], &[0.0, -1.0], None).unwrap();
        assert_eq!(selected(&above), vec![n[3], n[4], n[5], n[6], n[7], n[8]]);
    }

    #[test]
    fn line_is_unbounded_where_the_cylinder_is_capped() {
        let (mesh, n) = grid(Coords::new(2).unwrap());

        // The diagonal through (0, 0) and (1, 1) — the segment given is short,
        // but the line is infinite, so (2, 2) is on it too.
        let on = points_on_line(&mesh, &[0.0, 0.0], &[1.0, 1.0], None).unwrap();
        assert_eq!(selected(&on), vec![n[0], n[4], n[8]]);

        // The same axis as a thin cylinder stops at the end section.
        let capped = points_in_cylinder(&mesh, &[0.0, 0.0], &[1.0, 1.0], 1e-9, None).unwrap();
        assert_eq!(selected(&capped), vec![n[0], n[4]]);
    }

    #[test]
    fn cylinder_lateral_surface_excludes_the_caps() {
        let coords = Handle::new(Coords::new(3).unwrap());
        let mut mesh = Mesh::from_submesh(SubMesh::new(coords.clone(), ElementType::POI1));
        // On the tube (r = 1, z within [0, 2]), on the axis at mid-height,
        // on the bottom cap disc, and past the top.
        let pts = [
            [1.0, 0.0, 1.0],
            [0.0, 0.0, 1.0],
            [0.5, 0.0, 0.0],
            [1.0, 0.0, 3.0],
        ];
        let ids: Vec<NodeId> = pts
            .iter()
            .map(|p| {
                let n = Node::create_in(coords.clone(), p).unwrap();
                mesh.add_cell(&[n.id()]).unwrap();
                n.id()
            })
            .collect();

        let base = [0.0, 0.0, 0.0];
        let top = [0.0, 0.0, 2.0];

        // Lateral surface only: the cap point is inside the disc, not on the
        // tube, and the fourth point is beyond the end section.
        let on = points_on_cylinder(&mesh, &base, &top, 1.0, None).unwrap();
        assert_eq!(selected(&on), vec![ids[0]]);

        // The solid holds the first three.
        let inside = points_in_cylinder(&mesh, &base, &top, 1.0, None).unwrap();
        assert_eq!(selected(&inside), vec![ids[0], ids[1], ids[2]]);
    }

    #[test]
    fn cone_tapers_between_its_end_radii() {
        let coords = Handle::new(Coords::new(3).unwrap());
        let mut mesh = Mesh::from_submesh(SubMesh::new(coords.clone(), ElementType::POI1));
        // Cone from radius 2 at z = 0 to an apex at z = 2: the local radius is
        // 1 at mid-height. On the surface, inside, and outside.
        let pts = [
            [1.0, 0.0, 1.0], // exactly on the slant
            [0.4, 0.0, 1.0], // well inside
            [1.6, 0.0, 1.0], // outside
        ];
        let ids: Vec<NodeId> = pts
            .iter()
            .map(|p| {
                let n = Node::create_in(coords.clone(), p).unwrap();
                mesh.add_cell(&[n.id()]).unwrap();
                n.id()
            })
            .collect();

        let base = [0.0, 0.0, 0.0];
        let apex = [0.0, 0.0, 2.0];

        let on = points_on_cone(&mesh, &base, &apex, 2.0, 0.0, None).unwrap();
        assert_eq!(selected(&on), vec![ids[0]]);

        let inside = points_in_cone(&mesh, &base, &apex, 2.0, 0.0, None).unwrap();
        assert_eq!(selected(&inside), vec![ids[0], ids[1]]);

        // Equal radii degenerate to a cylinder: all three are within r = 2.
        let cyl = points_in_cone(&mesh, &base, &apex, 2.0, 2.0, None).unwrap();
        assert_eq!(selected(&cyl), vec![ids[0], ids[1], ids[2]]);
    }

    #[test]
    fn torus_is_a_tube_around_its_directrix() {
        let coords = Handle::new(Coords::new(3).unwrap());
        let mut mesh = Mesh::from_submesh(SubMesh::new(coords.clone(), ElementType::POI1));
        // Directrix: the circle of radius 2 in z = 0; minor radius 0.5.
        let pts = [
            [2.5, 0.0, 0.0], // on the tube, outer equator
            [2.0, 0.0, 0.0], // on the directrix, inside the tube
            [0.0, 0.0, 0.0], // the hole's centre, outside
            [0.0, 2.0, 0.5], // on the tube, a quarter turn away, top
        ];
        let ids: Vec<NodeId> = pts
            .iter()
            .map(|p| {
                let n = Node::create_in(coords.clone(), p).unwrap();
                mesh.add_cell(&[n.id()]).unwrap();
                n.id()
            })
            .collect();

        let center = [0.0, 0.0, 0.0];
        let axis = [0.0, 0.0, 1.0];

        let on = points_on_torus(&mesh, &center, &axis, 2.0, 0.5, None).unwrap();
        assert_eq!(selected(&on), vec![ids[0], ids[3]]);

        let inside = points_in_torus(&mesh, &center, &axis, 2.0, 0.5, None).unwrap();
        assert_eq!(selected(&inside), vec![ids[0], ids[1], ids[3]]);
    }

    #[test]
    fn result_mirrors_the_submeshes_including_the_empty_ones() {
        let coords = Handle::new(Coords::new(2).unwrap());
        let a = Node::create_in(coords.clone(), &[0.0, 0.0]).unwrap();
        let b = Node::create_in(coords.clone(), &[1.0, 0.0]).unwrap();
        let c = Node::create_in(coords.clone(), &[0.5, 5.0]).unwrap();

        // Submesh 0 sits on y = 0, submesh 1 sits high above it.
        let mut mesh = Mesh::from_submesh(SubMesh::new(coords.clone(), ElementType::SEG2));
        mesh.add_cell(&[a.id(), b.id()]).unwrap();
        let far = {
            let mut sm = SubMesh::new(coords.clone(), ElementType::POI1);
            sm.add_cell(&[c.id()]).unwrap();
            Handle::new(sm)
        };
        mesh.add_sub(far).unwrap();

        let sel = points_on_plane(&mesh, &[0.0, 0.0], &[0.0, 1.0], None).unwrap();
        assert_eq!(sel.len(), 2, "one POI1 submesh per input submesh");
        assert_eq!(
            sel.element_types().unwrap(),
            vec![ElementType::POI1, ElementType::POI1]
        );
        // The second zone selects nothing, and stays as an empty submesh.
        assert_eq!(sel.cell_counts().unwrap(), vec![2, 0]);
    }

    #[test]
    fn nodes_are_de_duplicated_in_order_of_first_appearance() {
        let coords = Handle::new(Coords::new(2).unwrap());
        let a = Node::create_in(coords.clone(), &[0.0, 0.0]).unwrap();
        let b = Node::create_in(coords.clone(), &[1.0, 0.0]).unwrap();
        let c = Node::create_in(coords.clone(), &[2.0, 0.0]).unwrap();

        // Two segments sharing node b: b appears twice in the connectivity.
        let mut mesh = Mesh::from_submesh(SubMesh::new(coords.clone(), ElementType::SEG2));
        mesh.add_cell(&[a.id(), b.id()]).unwrap();
        mesh.add_cell(&[b.id(), c.id()]).unwrap();

        let sel = points_on_plane(&mesh, &[0.0, 0.0], &[0.0, 1.0], None).unwrap();
        assert_eq!(selected(&sel), vec![a.id(), b.id(), c.id()]);
    }

    #[test]
    fn explicit_tolerance_widens_the_band() {
        let coords = Handle::new(Coords::new(2).unwrap());
        let a = Node::create_in(coords.clone(), &[0.0, 0.0]).unwrap();
        let b = Node::create_in(coords.clone(), &[1.0, 0.01]).unwrap();
        let mut mesh = Mesh::from_submesh(SubMesh::new(coords.clone(), ElementType::POI1));
        mesh.add_cell(&[a.id()]).unwrap();
        mesh.add_cell(&[b.id()]).unwrap();

        // The default precision (1e-6 × diagonal) leaves the second node out.
        let tight = points_on_plane(&mesh, &[0.0, 0.0], &[0.0, 1.0], None).unwrap();
        assert_eq!(selected(&tight), vec![a.id()]);

        // A tolerance wider than its offset takes it in.
        let loose = points_on_plane(&mesh, &[0.0, 0.0], &[0.0, 1.0], Some(0.02)).unwrap();
        assert_eq!(selected(&loose), vec![a.id(), b.id()]);
    }

    #[test]
    fn invalid_arguments_are_rejected() {
        let (mesh, _) = grid(Coords::new(2).unwrap());

        // Wrong dimension for the geometry argument.
        assert!(points_in_sphere(&mesh, &[0.0, 0.0, 0.0], 1.0, None).is_err());
        // Negative radius and negative tolerance.
        assert!(points_in_sphere(&mesh, &[0.0, 0.0], -1.0, None).is_err());
        assert!(points_in_sphere(&mesh, &[0.0, 0.0], 1.0, Some(-1e-9)).is_err());
        // Degenerate direction and axis.
        assert!(points_on_plane(&mesh, &[0.0, 0.0], &[0.0, 0.0], None).is_err());
        assert!(points_on_line(&mesh, &[1.0, 1.0], &[1.0, 1.0], None).is_err());
        // A torus needs a 3-D or an axisymmetric mesh.
        assert!(points_in_torus(&mesh, &[0.0, 0.0], &[0.0, 1.0], 1.0, 0.1, None).is_err());
    }

    #[test]
    fn axisymmetric_shapes_must_turn_about_the_axis() {
        // n[3 z + r] sits at (r, z), for r and z in {0, 1, 2}.
        let (m, n) = grid(Coords::axisymmetric());

        // Each operator, given a shape that is not of revolution about r = 0.
        let refused = [
            (
                "on_plane",
                points_on_plane(&m, &[0.0, 1.0], &[1.0, 0.0], None),
            ),
            (
                "below_plane",
                points_below_plane(&m, &[1.0, 0.0], &[1.0, 0.0], None),
            ),
            ("line a", points_on_line(&m, &[1.0, 0.0], &[0.0, 2.0], None)),
            ("line b", points_on_line(&m, &[0.0, 0.0], &[1.0, 2.0], None)),
            ("in_sphere", points_in_sphere(&m, &[1.0, 1.0], 1.0, None)),
            ("on_sphere", points_on_sphere(&m, &[1.0, 1.0], 1.0, None)),
            (
                "in_cylinder base",
                points_in_cylinder(&m, &[1.0, 0.0], &[0.0, 2.0], 0.5, None),
            ),
            (
                "in_cylinder top",
                points_in_cylinder(&m, &[0.0, 0.0], &[1.0, 2.0], 0.5, None),
            ),
            (
                "on_cylinder base",
                points_on_cylinder(&m, &[1.0, 0.0], &[0.0, 2.0], 0.5, None),
            ),
            (
                "on_cylinder top",
                points_on_cylinder(&m, &[0.0, 0.0], &[1.0, 2.0], 0.5, None),
            ),
            (
                "in_cone base",
                points_in_cone(&m, &[1.0, 0.0], &[0.0, 2.0], 1.0, 0.0, None),
            ),
            (
                "in_cone top",
                points_in_cone(&m, &[0.0, 0.0], &[1.0, 2.0], 1.0, 0.0, None),
            ),
            (
                "on_cone base",
                points_on_cone(&m, &[1.0, 0.0], &[0.0, 2.0], 1.0, 0.0, None),
            ),
            (
                "on_cone top",
                points_on_cone(&m, &[0.0, 0.0], &[1.0, 2.0], 1.0, 0.0, None),
            ),
            (
                "in_torus center",
                points_in_torus(&m, &[1.0, 1.0], &[0.0, 1.0], 1.0, 0.5, None),
            ),
            (
                "in_torus axis",
                points_in_torus(&m, &[0.0, 1.0], &[1.0, 0.0], 1.0, 0.5, None),
            ),
            (
                "on_torus center",
                points_on_torus(&m, &[1.0, 1.0], &[0.0, 1.0], 1.0, 0.5, None),
            ),
            (
                "on_torus axis",
                points_on_torus(&m, &[0.0, 1.0], &[1.0, 0.0], 1.0, 0.5, None),
            ),
        ];
        for (case, result) in &refused {
            assert!(result.is_err(), "{case} must be refused");
        }
        // The message names the call that selects the intended surface.
        let message = refused[0].1.as_ref().err().unwrap().to_string();
        assert!(message.contains("points_on_cylinder"), "{message}");

        // The same shapes turned about the axis are accepted, and select in
        // the meridian the surface of the body they name.
        let sel = |r: Result<Mesh>| selected(&r.unwrap());
        // The plane z = 1 is the row z = 1; its lower side, the two rows z ≤ 1.
        assert_eq!(
            sel(points_on_plane(&m, &[0.0, 1.0], &[0.0, 1.0], None)),
            vec![n[3], n[4], n[5]]
        );
        assert_eq!(
            sel(points_below_plane(&m, &[0.0, 1.0], &[0.0, 1.0], None)),
            n[..6].to_vec()
        );
        // The axis itself.
        assert_eq!(
            sel(points_on_line(&m, &[0.0, 0.0], &[0.0, 1.0], None)),
            vec![n[0], n[3], n[6]]
        );
        // The sphere of radius 1 centred at the origin: (1, 0) and (0, 1).
        assert_eq!(
            sel(points_on_sphere(&m, &[0.0, 0.0], 1.0, None)),
            vec![n[1], n[3]]
        );
        assert_eq!(
            sel(points_in_sphere(&m, &[0.0, 0.0], 1.0, None)),
            vec![n[0], n[1], n[3]]
        );
        // The cylinder of radius 1 over z ∈ [0, 1] is the segment r = 1.
        assert_eq!(
            sel(points_on_cylinder(&m, &[0.0, 0.0], &[0.0, 1.0], 1.0, None)),
            vec![n[1], n[4]]
        );
        assert_eq!(
            sel(points_in_cylinder(&m, &[0.0, 0.0], &[0.0, 1.0], 1.0, None)),
            vec![n[0], n[1], n[3], n[4]]
        );
        // The cone from radius 2 at z = 0 to its apex at z = 2 is the segment
        // from (2, 0) to (0, 2).
        assert_eq!(
            sel(points_on_cone(&m, &[0.0, 0.0], &[0.0, 2.0], 2.0, 0.0, None)),
            vec![n[2], n[4], n[6]]
        );
        assert_eq!(
            sel(points_in_cone(&m, &[0.0, 0.0], &[0.0, 2.0], 2.0, 0.0, None)),
            vec![n[0], n[1], n[2], n[3], n[4], n[6]]
        );
    }

    #[test]
    fn torus_is_a_circle_of_the_meridian() {
        // n[3 z + r] sits at (r, z), for r and z in {0, 1, 2}.
        let (m, n) = grid(Coords::axisymmetric());

        // The torus about the axis, centred at z = 1, of radii 1 and 1: in the
        // meridian, the circle of radius 1 centred at (1, 1).
        let on = points_on_torus(&m, &[0.0, 1.0], &[0.0, 1.0], 1.0, 1.0, None).unwrap();
        assert_eq!(selected(&on), vec![n[1], n[3], n[5], n[7]]);

        // Its solid adds the centre of that circle.
        let inside = points_in_torus(&m, &[0.0, 1.0], &[0.0, -1.0], 1.0, 1.0, None).unwrap();
        assert_eq!(selected(&inside), vec![n[1], n[3], n[4], n[5], n[7]]);
    }

    #[test]
    fn empty_mesh_selects_nothing() {
        let sel = points_in_sphere(&Mesh::empty(), &[0.0, 0.0], 1.0, None).unwrap();
        assert_eq!(sel.len(), 0);
    }
}
