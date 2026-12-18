//! Mesh-creation operators (the "mesher").
//!
//! Each generator lives in its own sub-module and is re-exported at this
//! level so callers can write `crate::ops::mesh::line(...)`.
//!
//! Internal helpers:
//! - [`triangulation`] — 2-D primitives (ear clipping, CDT,
//!   polygon-with-holes pipeline).
//! - `tetrahedralization` — 3-D primitives (exact predicates, Delaunay
//!   kernel) behind the tetrahedral mesher.
//! - `sweep_kernel` — the structured kernels behind [`sweep()`](fn@sweep),
//!   [`extrude()`] and [`revolve()`]: strips between two lines (SEG2 → QUA4,
//!   SEG3 → QUA8), volumes between two surfaces, and layered sweeps, linear
//!   or quadratic.

pub mod arc;
pub mod arrays;
pub mod barycenter;
pub mod border;
pub mod chain;
pub mod circle;
pub mod consolidate;
pub(crate) mod contour;
pub mod convert;
pub mod copy;
pub(crate) mod edge_key;
pub mod elements_on;
pub mod extrude;
pub mod from_live_nodes;
pub mod gauss_map;
pub mod gmsh;
pub mod grid_surface;
pub mod grid_surface2;
pub mod improve;
pub mod intersection;
pub mod line;
pub mod merge_nodes;
pub mod methods;
pub mod orient;
pub mod pave_surface;
pub mod pave_volume;
pub(crate) mod paving;
pub(crate) mod plaster;
pub mod poi1_from_nodes;
pub mod points;
pub mod predicates;
pub mod project;
pub mod quadratic;
pub(crate) mod rank;
pub mod revolve;
pub mod select;
pub mod skin;
pub mod sweep;
pub(crate) mod sweep_kernel;
pub(crate) mod tetrahedralization;
pub mod to_poi1;
pub mod transfinite;
pub mod transform;
pub mod triangulate_surface;
pub mod triangulate_volume;
pub mod triangulation;

pub use arc::arc;
pub use arrays::{
    from_arrays, CellBlock, CellLayout, CellValues, GaussRule, Imported, NodeOrder, NodeValues, Tag,
};
pub use barycenter::barycenter;
pub use border::border;
pub use chain::chain;
pub use circle::circle;
pub use consolidate::consolidate;
pub use convert::convert;
pub use copy::copy;
pub use elements_on::elements_on;
pub use extrude::extrude;
pub use from_live_nodes::from_live_nodes;
pub use gauss_map::{gauss_to_external, match_gauss};
pub use gmsh::{element_type_from_gmsh, read_gmsh, read_gmsh_str};
pub use grid_surface::{grid_surface, grid_surface_cancellable};
pub use grid_surface2::{grid_surface2, grid_surface2_cancellable};
pub use improve::{cleanup, merge_triangles, regularize};
pub use intersection::{difference, intersection};
pub use line::line;
pub use merge_nodes::merge_nodes;
pub use orient::{invert, orient};
pub use pave_surface::{pave_surface, pave_surface_cancellable};
pub use pave_volume::{pave_volume, pave_volume_cancellable};
pub use paving::FrontRelax;
pub use poi1_from_nodes::poi1_from_nodes;
pub use points::{
    points_below_plane, points_in_cone, points_in_cylinder, points_in_sphere, points_in_torus,
    points_on_cone, points_on_cylinder, points_on_line, points_on_plane, points_on_sphere,
    points_on_torus,
};
pub use project::project_on_sphere;
pub use quadratic::to_quadratic;
pub use revolve::revolve;
pub use select::{select_cells, select_nodes, select_sub_cells, select_sub_nodes};
pub use skin::skin;
pub use sweep::sweep;
pub use to_poi1::to_poi1;
pub use transfinite::transfinite;
pub use transform::{rotate, symmetry_line, symmetry_plane, symmetry_point, translate};
pub use triangulate_surface::{triangulate_surface, triangulate_surface_cancellable};
pub use triangulate_volume::{triangulate_volume, triangulate_volume_cancellable};
