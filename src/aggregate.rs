//! Common trait for the "parent" containers (Mesh, FiniteElementSpace,
//! Model). Each is essentially a `Vec<Handle<Sub>>` and exposes the same
//! access grammar (`len`, `get`, indexing, iteration).
//!
//! Goals:
//! - factor out the access mechanics (zero duplicated `__getitem__`);
//! - guarantee uniform access: a sub-mesh from a mesh, a sub-space from an
//!   FE-space, or a sub-model from a model are iterated and indexed in
//!   strictly the same way.
//!
//! # Example
//!
//! ```
//! use pyrucast::aggregate::Aggregate;
//! use pyrucast::handle::Handle;
//!
//! #[derive(serde::Serialize, serde::Deserialize)]
//! struct Item(u32);
//!
//! #[derive(Default)]
//! struct Bag { items: Vec<Handle<Item>> }
//!
//! impl Aggregate for Bag {
//!     type Sub = Item;
//!     fn items(&self) -> &[Handle<Item>] { &self.items }
//!     fn items_mut(&mut self) -> &mut Vec<Handle<Item>> { &mut self.items }
//!     fn type_name() -> &'static str { "Bag" }
//! }
//!
//! let mut b = Bag::default();
//! assert!(b.is_empty());
//! b.push(Handle::new(Item(42)));
//! assert_eq!(b.len(), 1);
//! let h = b.get(0).unwrap();
//! assert_eq!(h.read().0, 42);
//! ```

use crate::coords::{ensure_same_coords, Coords};
use crate::error::{PyrucastError, Result};
use crate::handle::Handle;
use std::any::Any;

/// Typed container of shared objects, each behind a [`Handle`].
///
/// All access mechanics (length, indexing, iteration) are derived from the
/// two required methods [`Aggregate::items`] and [`Aggregate::items_mut`].
///
/// ```
/// # use pyrucast::aggregate::Aggregate;
/// # use pyrucast::atoms::{ElementType, Node};
/// # use pyrucast::containers::field::{Field, SubField};
/// # use pyrucast::containers::mesh::{Mesh, SubMesh};
/// # use pyrucast::containers::node_field::NodeField;
/// # use pyrucast::coords::Coords;
/// # use pyrucast::handle::Handle;
/// # use pyrucast::ops::mesh;
/// # let coords = Handle::new(Coords::new(2).unwrap());
/// # let n: Vec<Node> = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]
/// #     .iter().map(|p| Node::create_in(coords.clone(), p).unwrap()).collect();
/// # let mut sm = SubMesh::new(coords.clone(), ElementType::TRI3);
/// # sm.add_cell(&[n[0].id(), n[1].id(), n[2].id()]).unwrap();
/// # let mesh = Mesh::from_submesh(sm);
/// # let support = mesh::poi1_from_nodes(&n).unwrap();
/// # let temp = NodeField::from_submesh(&support.get(0).unwrap(),
/// #                                    vec!["T".into()]).unwrap();
/// # temp.get(0).unwrap().write().set_uniform("T", 4.0).unwrap();
/// // All the access mechanics — length, indexing, iteration, union —
/// // are derived from two methods only, `items` and `items_mut`. One same
/// // vocabulary therefore holds for meshes, fields, models and
/// // matrices.
/// assert_eq!(mesh.len(), 1);
/// assert!(!mesh.is_empty());
/// assert_eq!(mesh.iter().count(), 1);
/// // And the union shares the zones rather than copying them.
/// # use pyrucast::handle::Handle as H;
/// let both = mesh.union(&support)?;
/// assert_eq!(both.len(), 2);
/// assert!(H::same_object(&both.get(0)?, &mesh.get(0)?));
/// # Ok::<(), pyrucast::PyrucastError>(())
/// ```
pub trait Aggregate: Default {
    /// Type of the sub-object held (referenced via `Handle<Sub>`).
    type Sub: Any + Send + Sync;

    /// Reference to the internal list of handles.
    fn items(&self) -> &[Handle<Self::Sub>];

    /// Mutable reference to the internal list of handles.
    fn items_mut(&mut self) -> &mut Vec<Handle<Self::Sub>>;

    /// Human-readable name of this aggregate type (e.g. `"Mesh"`).
    /// Used by the default `Debug` and `Display` implementations.
    fn type_name() -> &'static str;

    /// Construct an empty aggregate (no sub-items). Equivalent to `Default::default()`.
    fn empty() -> Self
    where
        Self: Sized,
    {
        Self::default()
    }

    /// Plural label for the sub-item used by the default `Display`
    /// (e.g. `"submesh(es)"`). Defaults to `"item(s)"`.
    fn sub_display_name() -> &'static str {
        "item(s)"
    }

    /// Optional suffix appended by the default `Display` after the count
    /// (e.g. `", 12 cell(s) total"`). Defaults to nothing.
    fn display_extra(&self) -> Option<String> {
        None
    }

    /// Union of `self` and `other` into a fresh aggregate.
    ///
    /// Exposed to Rust as [`Aggregate::union`] and to Python as `a | b`.
    /// Sub-objects are deduplicated **by handle identity**
    /// ([`Handle::same_object`]): a sub already present (the same object) is
    /// not added twice. Order is first-seen. Domain constraints (e.g.
    /// `Coords` compatibility for `Mesh`) are enforced via
    /// [`Aggregate::try_extend_from`]. After the union, [`Aggregate::finalize`]
    /// runs — a no-op for most aggregates. The two field types override it
    /// **asymmetrically**: `NodeField` *fuses* zones sharing the same support
    /// (`node_field::consolidate`), whereas `ElementField` only *checks* that no
    /// component is carried by two zones on one support
    /// (`check_unique_component_per_support`) and leaves component-disjoint zones
    /// side by side — fuse them explicitly with `element_field::consolidate`.
    fn merge(&self, other: &Self) -> Result<Self>
    where
        Self: Sized,
    {
        let mut result = Self::default();
        result.try_extend_from(self)?;
        result.try_extend_from(other)?;
        result.finalize()?;
        Ok(result)
    }

    /// Union with another aggregate — the named Rust entry point for the
    /// composition operator (`a | b` in Python). Alias of
    /// [`Aggregate::merge`]; see it for the deduplication and finalization
    /// semantics.
    fn union(&self, other: &Self) -> Result<Self>
    where
        Self: Sized,
    {
        self.merge(other)
    }

    /// Union with a single sub-object `h`: a fresh aggregate holding
    /// `self`'s subs plus `h`, unless `h` itself is already present: the
    /// [`Aggregate::merge`] of `self` with `h` alone. Python: `aggregate | sub`.
    fn union_sub(&self, h: &Handle<Self::Sub>) -> Result<Self>
    where
        Self: Sized,
    {
        let mut alone = Self::default();
        alone.add_sub(h.clone())?;
        self.merge(&alone)
    }

    /// Mirror of [`Aggregate::union_sub`] with the sub-object **first**: a
    /// fresh aggregate holding `h`, then `self`'s subs, skipping `h` itself if
    /// present. Only the zone order differs. Python: `sub | aggregate`.
    fn union_sub_first(&self, h: &Handle<Self::Sub>) -> Result<Self>
    where
        Self: Sized,
    {
        let mut alone = Self::default();
        alone.add_sub(h.clone())?;
        alone.merge(self)
    }

    /// Fresh aggregate holding the sub-objects at `indices` (already
    /// resolved against `len`, in the given order). Each handle is shared
    /// (refcount bump), not deep-copied. Backs Python slicing (`agg[i:j:k]`).
    ///
    /// Reuses [`Aggregate::add_sub`] — so [`Aggregate::check_push`] invariants
    /// (e.g. `Coords` compatibility for `Mesh`) still hold — then runs
    /// [`Aggregate::finalize`]. A slice yields distinct indices, so no handle
    /// is added twice; on an already-finalized source `finalize` is a no-op.
    fn subset<I: IntoIterator<Item = usize>>(&self, indices: I) -> Result<Self>
    where
        Self: Sized,
    {
        let mut out = Self::default();
        for i in indices {
            out.add_sub(self.get(i)?)?;
        }
        out.finalize()?;
        Ok(out)
    }

    /// A fresh aggregate holding each sub once, at its first place: a sub listed
    /// again — the same object ([`Handle::same_object`]) — is dropped. The subs
    /// are shared, not copied, and `self` is left untouched: what the union
    /// does across two aggregates, done within one. A mesh built one zone per
    /// subspace lists twice a zone two physics share; deduplicated, a field
    /// can be built on it.
    ///
    /// ```
    /// # use pyrucast::aggregate::Aggregate;
    /// # use pyrucast::atoms::{ElementType, Node};
    /// # use pyrucast::containers::mesh::{Mesh, SubMesh};
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # let coords = Handle::new(Coords::new(1).unwrap());
    /// # let a = Node::create_in(coords.clone(), &[0.0]).unwrap();
    /// # let b = Node::create_in(coords.clone(), &[1.0]).unwrap();
    /// # let mut sm = SubMesh::new(coords.clone(), ElementType::SEG2);
    /// # sm.add_cell(&[a.id(), b.id()]).unwrap();
    /// let mut twice = Mesh::from_submesh(sm);
    /// twice.add_sub(twice.get(0)?)?;
    /// assert_eq!(twice.len(), 2);
    /// let once = twice.deduplicate();
    /// assert_eq!(once.len(), 1);
    /// assert!(once.get(0)?.same_object(&twice.get(0)?));
    /// # Ok::<(), pyrucast::PyrucastError>(())
    /// ```
    fn deduplicate(&self) -> Self
    where
        Self: Sized,
    {
        let mut out = Self::default();
        for h in self.iter() {
            // Taken from a valid aggregate, the sub already meets its checks.
            if !out.contains_handle(h) {
                out.push(h.clone());
                out.post_push();
            }
        }
        out
    }

    /// Hook called at the end of [`Aggregate::merge`], once the union by
    /// handle is complete. Override to fuse/normalize sub-objects beyond
    /// handle identity (e.g. fields fusing two zones on the same support).
    /// The default is a no-op.
    fn finalize(&mut self) -> Result<()>
    where
        Self: Sized,
    {
        Ok(())
    }

    fn len(&self) -> usize {
        self.items().len()
    }

    fn is_empty(&self) -> bool {
        self.items().is_empty()
    }

    /// The sole sub-handle of a **unitary** aggregate (exactly one sub).
    ///
    /// This is the parent→sub coercion primitive (see `CONVENTIONS.md`,
    /// "Aggregates: one or several, transparently") used at the few boundaries that
    /// genuinely need a single sub — e.g. a `SubNodeField` support accepting
    /// a unitary `Mesh`. Errors with a clear message if the aggregate holds
    /// zero or more than one sub.
    fn unit(&self) -> Result<Handle<Self::Sub>> {
        match self.items() {
            [h] => Ok(h.clone()),
            items => Err(PyrucastError::Message(format!(
                "expected a unitary {} (exactly one {}), found {}",
                Self::type_name(),
                Self::sub_display_name(),
                items.len(),
            ))),
        }
    }

    /// Clone of the `i`-th handle. Explicit error if `i` is out of bounds.
    fn get(&self, i: usize) -> Result<Handle<Self::Sub>> {
        self.items().get(i).cloned().ok_or_else(|| {
            PyrucastError::Message(format!("index {} out of bounds (len={})", i, self.len()))
        })
    }

    /// Append a handle at the tail. Any extra validation (Coords
    /// compatibility, duplicates, ...) is the caller's responsibility.
    fn push(&mut self, h: Handle<Self::Sub>) {
        self.items_mut().push(h);
    }

    /// Iterator over the internal handles.
    fn iter(&self) -> std::slice::Iter<'_, Handle<Self::Sub>> {
        self.items().iter()
    }

    /// Append all handles from `other` into `self` (clone each handle).
    fn extend_from(&mut self, other: &Self) {
        for h in other.iter() {
            self.items_mut().push(h.clone());
        }
    }

    /// Whether a sub naming the same object as `h` is already held
    /// ([`Handle::same_object`]). Basis of the union's deduplication.
    fn contains_handle(&self, h: &Handle<Self::Sub>) -> bool {
        self.items().iter().any(|existing| existing.same_object(h))
    }

    /// The `Coords` the nodes of `sub` belong to. `None`, the default, for a sub
    /// that holds no node.
    ///
    /// ```
    /// # use pyrucast::aggregate::Aggregate;
    /// # use pyrucast::atoms::Node;
    /// # use pyrucast::containers::mesh::Mesh;
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # use pyrucast::ops::mesh;
    /// # let coords = Handle::new(Coords::new(1)?);
    /// # let node = Node::create_in(coords.clone(), &[0.0])?;
    /// let point = mesh::poi1_from_nodes(&[node])?;
    /// let found = Mesh::sub_coords(&point.get(0)?.read());
    /// assert!(found.is_some_and(|c| c.same_object(&coords)));
    /// # Ok::<(), pyrucast::PyrucastError>(())
    /// ```
    fn sub_coords(_sub: &Self::Sub) -> Option<Handle<Coords>> {
        None
    }

    /// The `Coords` the nodes of this aggregate belong to, read on its first sub.
    /// Errors without subs, or when the subs hold no node.
    ///
    /// ```
    /// # use pyrucast::aggregate::Aggregate;
    /// # use pyrucast::atoms::Node;
    /// # use pyrucast::containers::mesh::Mesh;
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # use pyrucast::ops::mesh;
    /// # let coords = Handle::new(Coords::new(1)?);
    /// # let node = Node::create_in(coords.clone(), &[0.0])?;
    /// let point = mesh::poi1_from_nodes(&[node])?;
    /// assert!(point.coords()?.same_object(&coords));
    /// assert!(Mesh::empty().coords().is_err());
    /// # Ok::<(), pyrucast::PyrucastError>(())
    /// ```
    fn coords(&self) -> Result<Handle<Coords>> {
        let first = self.items().first();
        let coords = first.and_then(|h| Self::sub_coords(&h.read()));
        let name = Self::type_name();
        coords.ok_or_else(|| PyrucastError::Message(format!("this {name} stands on no Coords")))
    }

    /// Refuse ("mismatched Coords") an `other` whose nodes belong to another
    /// `Coords`: a node id only names a node inside its own. An operator that
    /// matches the nodes of two objects by id runs it once, when it starts.
    /// Nothing is refused when one of them stands on no `Coords`.
    ///
    /// ```
    /// # use pyrucast::aggregate::Aggregate;
    /// # use pyrucast::atoms::Node;
    /// # use pyrucast::containers::mesh::Mesh;
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # use pyrucast::ops::mesh;
    /// // Two points, each on a `Coords` of its own.
    /// let point = || {
    ///     let coords = Handle::new(Coords::new(1)?);
    ///     mesh::poi1_from_nodes(&[Node::create_in(coords, &[0.0])?])
    /// };
    /// let (a, b) = (point()?, point()?);
    /// assert!(a.check_same_coords(&a).is_ok());
    /// assert!(a.check_same_coords(&b).is_err());
    /// assert!(a.check_same_coords(&Mesh::empty()).is_ok());
    /// # Ok::<(), pyrucast::PyrucastError>(())
    /// ```
    fn check_same_coords(&self, other: &impl Aggregate) -> Result<()> {
        ensure_same_coords(self.coords().ok(), other.coords().ok())
    }

    /// Hook called before inserting a single handle. The default refuses
    /// ("mismatched Coords") a sub on another `Coords` than this aggregate.
    /// Override to enforce another constraint.
    fn check_push(&self, h: &Handle<Self::Sub>) -> Result<()> {
        ensure_same_coords(self.coords().ok(), Self::sub_coords(&h.read()))
    }

    /// Hook called after a handle has been successfully pushed. Override to
    /// perform side-effects such as cache invalidation.
    /// The default is a no-op.
    fn post_push(&mut self) {}

    /// Hook called by [`Aggregate::add_sub`] after
    /// [`Aggregate::check_push`]: what a sub must meet to join the aggregate
    /// **as it is** (e.g. a field's component already carried on the same
    /// support). A union skips it — its [`Aggregate::finalize`] fuses or
    /// validates the whole result instead. The default accepts everything.
    fn check_add(&self, _h: &Handle<Self::Sub>) -> crate::error::Result<()> {
        Ok(())
    }

    /// Check compatibility (via [`Aggregate::check_push`] and
    /// [`Aggregate::check_add`]) then append a single handle.
    fn add_sub(&mut self, h: Handle<Self::Sub>) -> crate::error::Result<()> {
        self.check_push(&h)?;
        self.check_add(&h)?;
        self.push(h);
        self.post_push();
        Ok(())
    }

    /// [`Aggregate::add_sub`] for a whole aggregate: append **every** sub of
    /// `other` at the tail, in order, each one going through
    /// [`Aggregate::check_push`] / [`Aggregate::post_push`]. Handles are
    /// shared (refcount bump), not deep-copied.
    ///
    /// Like `add_sub` this is a low-level **concatenation** primitive: no
    /// deduplication, no [`Aggregate::finalize`]. The usual composition API
    /// is the union (`|` in Python, [`Aggregate::union`] in Rust), which
    /// leaves both operands untouched, skips subs already held and finalizes
    /// — see `CONVENTIONS.md`.
    ///
    /// ```
    /// # use pyrucast::aggregate::Aggregate;
    /// # use pyrucast::atoms::ElementType;
    /// # use pyrucast::containers::mesh::{Mesh, SubMesh};
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// let coords = Handle::new(Coords::new(2).unwrap());
    /// let mut a = Mesh::from_submesh(SubMesh::new(coords.clone(), ElementType::TRI3));
    /// let b = Mesh::from_submesh(SubMesh::new(coords, ElementType::QUA4));
    /// a.add_subs(&b)?;
    /// assert_eq!(a.len(), 2);
    /// # Ok::<(), pyrucast::PyrucastError>(())
    /// ```
    fn add_subs(&mut self, other: &Self) -> crate::error::Result<()>
    where
        Self: Sized,
    {
        for h in other.iter() {
            self.add_sub(h.clone())?;
        }
        Ok(())
    }

    /// Check compatibility (via [`Aggregate::check_push`] on the first item of `other`)
    /// then append handles from `other` into `self`, **deduplicating by
    /// handle identity** ([`Handle::same_object`]): a sub already present is
    /// skipped. This is the union semantics of `|`.
    fn try_extend_from(&mut self, other: &Self) -> crate::error::Result<()> {
        if let Some(h) = other.items().first() {
            self.check_push(h)?;
        }
        // Scanning the whole list per handle makes a chain of unions quadratic
        // in the zone count. Past a handful of zones, index the identities once.
        const SCAN_BELOW: usize = 16;
        if self.len() + other.len() <= SCAN_BELOW {
            for h in other.iter() {
                if self.contains_handle(h) {
                    continue;
                }
                self.items_mut().push(h.clone());
                self.post_push();
            }
            return Ok(());
        }
        let mut held: std::collections::HashSet<usize> =
            self.items().iter().map(|h| h.id()).collect();
        for h in other.iter() {
            if !held.insert(h.id()) {
                continue;
            }
            self.items_mut().push(h.clone());
            self.post_push();
        }
        Ok(())
    }
}

/// The first two positions of `agg` holding the same sub
/// ([`Handle::same_object`]), in order — `None` when each sub is held once.
pub(crate) fn repeated_sub<A: Aggregate>(agg: &A) -> Option<(usize, usize)> {
    for (i, h) in agg.iter().enumerate() {
        if let Some(first) = agg.iter().take(i).position(|z| z.same_object(h)) {
            return Some((first, i));
        }
    }
    None
}

// ─── Debug helper: recurse into each sub-object ─────────────────────────────

/// Wraps an aggregate's handle slice so its `Debug` **dereferences** each
/// handle and prints the full `Debug` of the pointed-to sub-object, instead
/// of the handle's short tag.
///
/// Honours the alternate (`{:#?}`) flag, so the sub-objects are
/// pretty-printed and indented when the aggregate is.
///
/// Safe against the non-reentrant per-object lock: one read guard is held at
/// a time, on a different sub-object each turn, and every sub-object `Debug`
/// is itself lock-free.
///
/// ```
/// # use pyrucast::aggregate::Aggregate;
/// # use pyrucast::atoms::{ElementType, Node};
/// # use pyrucast::containers::field::{Field, SubField};
/// # use pyrucast::containers::mesh::{Mesh, SubMesh};
/// # use pyrucast::containers::node_field::NodeField;
/// # use pyrucast::coords::Coords;
/// # use pyrucast::handle::Handle;
/// # use pyrucast::ops::mesh;
/// # let coords = Handle::new(Coords::new(2).unwrap());
/// # let n: Vec<Node> = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]
/// #     .iter().map(|p| Node::create_in(coords.clone(), p).unwrap()).collect();
/// # let mut sm = SubMesh::new(coords.clone(), ElementType::TRI3);
/// # sm.add_cell(&[n[0].id(), n[1].id(), n[2].id()]).unwrap();
/// # let mesh = Mesh::from_submesh(sm);
/// # let support = mesh::poi1_from_nodes(&n).unwrap();
/// # let temp = NodeField::from_submesh(&support.get(0).unwrap(),
/// #                                    vec!["T".into()]).unwrap();
/// # temp.get(0).unwrap().write().set_uniform("T", 4.0).unwrap();
/// # use pyrucast::aggregate::DebugItems;
/// // A `Debug` view that **dereferences** the handles: without it, an
/// // aggregate would show as a list of pointers. The output is a
/// // **map** `#tag: object`, the tag naming the zone.
/// let text = format!("{:?}", DebugItems(Aggregate::items(&mesh)));
/// assert!(text.starts_with('{'));
/// assert!(text.contains('#'));
/// assert!(text.contains("TRI3"));
/// # Ok::<(), pyrucast::PyrucastError>(())
/// ```
pub struct DebugItems<'a, S: Any + Send + Sync>(pub &'a [Handle<S>]);

impl<S: Any + Send + Sync + std::fmt::Debug> std::fmt::Debug for DebugItems<'_, S> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        // A **map** rather than a list: an aggregate *is* a collection of
        // handles, and the tag is what tells two runs apart — whether zone `[0]`
        // is still the same object. A sub-object cannot show it itself: it does
        // not know the handle that carries it, only its holder does.
        let mut map = f.debug_map();
        for h in self.0 {
            map.entry(h, &DebugItem(h));
        }
        map.finish()
    }
}

/// Pre-formatted text shown **unquoted** inside a `debug_struct`.
///
/// `display_extra` produces a ready-made suffix (`", 6 cell(s) total"`), meant
/// for `Display`. Feeding it to `debug_struct` as a plain string would print it
/// between quotes; this wrapper keeps it readable while `Debug` stays idiomatic.
///
/// Public only because [`crate::impl_aggregate_std_traits`] expands to it in
/// the caller's crate; hidden from the documentation, it is no API.
#[doc(hidden)]
pub struct Unquoted<'a>(pub &'a str);

impl std::fmt::Debug for Unquoted<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.0)
    }
}

/// A single dereferenced handle (see [`DebugItems`]).
struct DebugItem<'a, S: Any + Send + Sync>(&'a Handle<S>);

impl<S: Any + Send + Sync + std::fmt::Debug> std::fmt::Debug for DebugItem<'_, S> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        // No fallback: holding the handle guarantees the object is there.
        let s = self.0.read();
        if f.alternate() {
            write!(f, "{:#?}", *s)
        } else {
            write!(f, "{:?}", *s)
        }
    }
}

// ─── Helper: Python indexing (signed → unsigned) ────────────────────────────

/// Normalize a Python index (possibly negative) against `len`.
///
/// Returns `Some(positive_idx)` if valid, `None` otherwise. The call site
/// turns `None` into the appropriate error (`PyIndexError` on the Python
/// side, `PyrucastError::Message` on the Rust side).
///
/// ```
/// # use pyrucast::aggregate::normalize_index;
/// // Python's negative indexing, the same in Rust.
/// assert_eq!(normalize_index(-1, 3), Some(2));
/// assert_eq!(normalize_index(0, 3), Some(0));
/// assert_eq!(normalize_index(3, 3), None); // hors bornes
/// ```
pub fn normalize_index(idx: isize, len: usize) -> Option<usize> {
    let n = len as isize;
    let i = if idx < 0 { n + idx } else { idx };
    if i < 0 || i >= n {
        None
    } else {
        Some(i as usize)
    }
}

// ─── Python macro: uniform __len__ / __getitem__ ────────────────────────────

/// Defines `__len__` and `__getitem__` on a `pyclass` that owns an `inner`
/// field implementing [`Aggregate`], wrapping each sub-handle in a
/// `$Sub { handle: h }` wrapper.
///
/// Python iteration (`for x in parent:`) naturally falls back to the
/// sequence protocol: if `__iter__` is not defined, CPython falls back to
/// `__getitem__` until it receives an `IndexError`.
///
/// # Struct precondition
///
/// The struct `$T` **must** have a field named `inner` that implements
/// [`Aggregate`]. The name `inner` is hardcoded by this macro.
///
/// `$Inner` is the **Rust** aggregate type stored in `$T`'s `inner` field
/// (e.g. `Mesh` behind `PyMesh`); it owns the
/// `union`/`union_sub`/`union_sub_first`/`union_subs` constructors that back
/// the `|` operator. The macro wires the aggregate-level `|` (on `$T`, both
/// senses: `__or__` and the reflected `__ror__` for `sub | agg`) **and** the
/// sub-level `|` (on `$Sub`), so a single invocation gives the whole uniform
/// union surface.
///
/// # Type stubs
///
/// `__getitem__` / `__or__` / `__ror__` are **polymorphic**: their Rust
/// signature is `&Bound<PyAny> -> Py<PyAny>`, from which `pyo3-stub-gen` can
/// only infer `typing.Any` — which costs every aggregate its IDE completion
/// (`mesh[0].` suggesting nothing). They therefore live in `#[pymethods]`
/// blocks **deliberately left undecorated**, invisible to the stub generator,
/// and their `.pyi` entries are written by hand in Python syntax: `$stub` for
/// the aggregate, `$sub_stub` for the sub-object. Both are parsed by
/// `gen_methods_from_python!`, which binds them to the Rust type named by the
/// `class` line (hence `class PyMesh:`, not `class Mesh:`), so each aggregate
/// states its own return types *and* its own docstrings.
///
/// The undecorated blocks are **closed**: a method added there would silently
/// vanish from the stub. Anything new goes in the decorated blocks.
///
/// # Usage
///
/// ```
/// # use pyrucast::atoms::{ElementType, Node};
/// # use pyrucast::coords::Coords;
/// use pyo3::prelude::*;
/// use pyrucast::containers::mesh::{Mesh, SubMesh};
/// use pyrucast::handle::Handle;
///
/// #[pyclass]
/// struct Zones { inner: Mesh }
/// #[pyclass]
/// struct Zone { handle: Handle<SubMesh> }
///
/// pyrucast::impl_aggregate_pymethods!(
///     Zones, Zone, "Zones", zone, Mesh,
///     r#"
/// class Zones:
///     def __getitem__(self, key: int) -> pyo3_stub_gen.RustType["Zone"]:
///         """`zones[i]` → the zone i."""
///     "#,
///     r#"
/// class Zone:
///     def __or__(self, other: pyo3_stub_gen.RustType["Zone"]) -> pyo3_stub_gen.RustType["Zones"]:
///         """`zone | zone` → a fresh `Zones` holding both."""
///     "#
/// );
///
/// # let coords = Handle::new(Coords::new(2).unwrap());
/// # let n: Vec<Node> = [[0.0, 0.0], [1.0, 0.0]]
/// #     .iter().map(|p| Node::create_in(coords.clone(), p).unwrap()).collect();
/// # let mut sm = SubMesh::new(coords.clone(), ElementType::SEG2);
/// # sm.add_cell(&[n[0].id(), n[1].id()])?;
/// // What needs no interpreter runs from Rust as well.
/// let zones = Zones { inner: Mesh::from_submesh(sm) };
/// assert_eq!(zones.__len__()?, 1);
/// assert!(zones.unit().is_ok());
/// # Ok::<(), PyErr>(())
/// ```
///
/// The `$sub` snake-name only names the zone at the call site: no method is
/// derived from it.
#[cfg(feature = "python-api")]
#[macro_export]
macro_rules! impl_aggregate_pymethods {
    (
        $T:ident, $Sub:ident, $name:literal, $sub:ident, $Inner:ty,
        $stub:literal, $sub_stub:literal
        $(, $components:ident)?
    ) => {
        $crate::paste::paste! {
            #[cfg_attr(
                feature = "stub-gen",
                pyo3_stub_gen::derive::gen_stub_pymethods
            )]
            #[pyo3::pymethods]
            impl $T {
                fn __len__(&self) -> pyo3::PyResult<usize> {
                    Ok($crate::aggregate::Aggregate::len(&self.inner))
                }
            }

            // Polymorphic subscript — **closed block**, undecorated on purpose:
            // its `.pyi` entry comes from `$stub`, not from the generator.
            #[pyo3::pymethods]
            impl $T {
                /// `agg[i]` → the typed **view** of zone `i` (negative indices
                /// supported); `agg[i:j:k]` → a **fresh aggregate** of the same
                /// type holding the sliced zones (Python slicing: step, negative
                /// bounds). For field aggregates, a **string** key `agg["u_x"]`
                /// or a **list** key `agg[["u_x", "u_y"]]` returns a fresh field
                /// keeping only those components (`filter_components`). Other key
                /// types raise `TypeError`. The Python-facing wording, which
                /// differs per aggregate, lives in `$stub`.
                fn __getitem__(
                    &self,
                    py: pyo3::Python<'_>,
                    key: &pyo3::Bound<'_, pyo3::PyAny>,
                ) -> pyo3::PyResult<pyo3::Py<pyo3::PyAny>> {
                    let n = $crate::aggregate::Aggregate::len(&self.inner);

                    // Slice: agg[1:3], agg[::2], agg[-2:] ...
                    if let Ok(slice) = key.cast::<pyo3::types::PySlice>() {
                        let ind = slice.indices(n as isize)?;
                        let mut idxs = Vec::new();
                        let mut i = ind.start;
                        if ind.step > 0 {
                            while i < ind.stop {
                                idxs.push(i as usize);
                                i += ind.step;
                            }
                        } else {
                            while i > ind.stop {
                                idxs.push(i as usize);
                                i += ind.step;
                            }
                        }
                        let inner = $crate::aggregate::Aggregate::subset(&self.inner, idxs)?;
                        return Ok(pyo3::Py::new(py, $T { inner })?.into_any());
                    }

                    $(
                        // Component key(s) — only for field aggregates (the
                        // `$components` flag). `agg["u_x"]` (a single name) or
                        // `agg[["u_x", "u_y"]]` (a list) → filter_components.
                        // Checked before the integer branch; ints never extract
                        // as `String`/`Vec<String>`, so `agg[0]` still works.
                        let _ = stringify!($components);
                        if let Ok(name) = key.extract::<String>() {
                            let inner =
                                $crate::containers::field::Field::filter_components(&self.inner, name);
                            return Ok(pyo3::Py::new(py, $T { inner })?.into_any());
                        }
                        if let Ok(names) = key.extract::<Vec<String>>() {
                            let inner =
                                $crate::containers::field::Field::filter_components(&self.inner, names);
                            return Ok(pyo3::Py::new(py, $T { inner })?.into_any());
                        }
                    )?

                    // Integer: agg[0], agg[-1]
                    let idx: isize = key.extract().map_err(|_| {
                        pyo3::exceptions::PyTypeError::new_err(concat!(
                            $name,
                            " indices must be integers or slices"
                        ))
                    })?;
                    let i = $crate::aggregate::normalize_index(idx, n).ok_or_else(|| {
                        pyo3::exceptions::PyIndexError::new_err(format!(
                            concat!($name, " index {} out of range (len={})"),
                            idx, n
                        ))
                    })?;
                    let h = $crate::aggregate::Aggregate::get(&self.inner, i)?;
                    Ok(pyo3::Py::new(py, $Sub { handle: h })?.into_any())
                }
            }

            #[cfg_attr(
                feature = "stub-gen",
                pyo3_stub_gen::derive::gen_stub_pymethods
            )]
            #[pyo3::pymethods]
            impl $T {
                /// The sole sub-object **view** of a unitary aggregate
                /// (exactly one sub), else a clear error. Use it where the
                /// single-zone case needs a sub method: `parent.unit().m(...)`.
                /// More honest than `parent[0]` (which silently takes the
                /// first of several) — see `CONVENTIONS.md`.
                fn unit(&self) -> pyo3::PyResult<$Sub> {
                    let h = $crate::aggregate::Aggregate::unit(&self.inner)?;
                    Ok($Sub { handle: h })
                }

                /// A fresh aggregate holding each zone once, at its first place:
                /// a zone listed again — the same object — is dropped. The zones
                /// are shared, not copied, and this aggregate is left untouched.
                /// A mesh built one zone per subspace (`fespace.mesh()`) lists
                /// twice a zone two physics share; deduplicated, a field can be
                /// built on it.
                fn deduplicate(&self) -> Self {
                    Self {
                        inner: $crate::aggregate::Aggregate::deduplicate(&self.inner),
                    }
                }

                /// An aggregate without any zone, the starting point of a union built
                /// in a loop: `agg = agg | zone`.
                #[staticmethod]
                fn empty() -> Self {
                    Self {
                        inner: $crate::aggregate::Aggregate::empty(),
                    }
                }

                fn __repr__(&self) -> pyo3::PyResult<String> {
                    Ok(format!("{:?}", self.inner))
                }

                fn __str__(&self) -> pyo3::PyResult<String> {
                    Ok(format!("{}", self.inner))
                }

                /// Print the full content (third display level) to stdout:
                /// every sub-object's values/topology, beyond `repr`'s bounded
                /// structure. Returns nothing.
                #[pyo3(signature = (precision=3, max_rows=20, max_cols=12))]
                fn dump(
                    &self,
                    py: pyo3::Python<'_>,
                    precision: usize,
                    max_rows: usize,
                    max_cols: usize,
                ) -> pyo3::PyResult<()> {
                    let text = $crate::dump::Dump::render(
                        &self.inner,
                        &$crate::dump::DumpOptions { precision, max_rows, max_cols },
                    );
                    $crate::dump::py_print(py, &text)
                }
            }

            // Polymorphic union — **closed block**, undecorated on purpose:
            // its `.pyi` entries come from `$stub`, not from the generator.
            #[pyo3::pymethods]
            impl $T {
                /// `a | b` — **union** of this aggregate with `other`. `other`
                /// may be another aggregate of the same type or a single
                /// sub-object. Sub-objects already present (the same object)
                /// are not added twice; remaining handles are **shared**
                /// (refcount bump), not deep-copied. Same-support zones are
                /// handled **asymmetrically** by the two field types:
                /// `NodeField` *fuses* them (union of components), whereas
                /// `ElementField` keeps component-disjoint zones side by side
                /// and only rejects a component carried by two zones on one
                /// support — fuse those explicitly with `element_field::consolidate`
                /// (`element_field::consolidate`). Returns `NotImplemented` for any
                /// other type so Python can fall back to the right operand's
                /// `__ror__`.
                fn __or__(
                    &self,
                    py: pyo3::Python<'_>,
                    other: &pyo3::Bound<'_, pyo3::PyAny>,
                ) -> pyo3::PyResult<pyo3::Py<pyo3::PyAny>> {
                    use $crate::aggregate::Aggregate;
                    if let Ok(o) = other.extract::<pyo3::PyRef<'_, $T>>() {
                        let inner = self.inner.union(&o.inner)?;
                        return Ok(pyo3::Py::new(py, $T { inner })?.into_any());
                    }
                    if let Ok(s) = other.extract::<pyo3::PyRef<'_, $Sub>>() {
                        let inner = self.inner.union_sub(&s.handle)?;
                        return Ok(pyo3::Py::new(py, $T { inner })?.into_any());
                    }
                    Ok(py.NotImplemented())
                }

                /// Right-hand `sub | aggregate`: the **union with the
                /// sub-object first**, then this aggregate's zones — the
                /// mirror of `aggregate | sub`, with the same deduplication
                /// and finalization. Reached when the left operand's `__or__`
                /// returns `NotImplemented` (a sub-object only knows how to
                /// union another sub-object), so both senses of `|` are
                /// accepted and differ only in zone order. Returns
                /// `NotImplemented` for any other left-hand type.
                fn __ror__(
                    &self,
                    py: pyo3::Python<'_>,
                    other: &pyo3::Bound<'_, pyo3::PyAny>,
                ) -> pyo3::PyResult<pyo3::Py<pyo3::PyAny>> {
                    use $crate::aggregate::Aggregate;
                    if let Ok(s) = other.extract::<pyo3::PyRef<'_, $Sub>>() {
                        let inner = self.inner.union_sub_first(&s.handle)?;
                        return Ok(pyo3::Py::new(py, $T { inner })?.into_any());
                    }
                    Ok(py.NotImplemented())
                }
            }

            // Sub-level `|` (uniform with the aggregate-level one above):
            // `sub | sub` → a fresh aggregate holding both sub-objects.
            // **Closed block**, undecorated on purpose: its `.pyi` entry comes
            // from `$sub_stub`, not from the generator.
            #[pyo3::pymethods]
            impl $Sub {
                /// `sub | sub` → a fresh aggregate holding both sub-objects
                /// (first-seen order, deduplicated by handle, then finalized).
                /// Sub-handles are shared (refcount bump). Returns
                /// `NotImplemented` for any other right-hand type.
                fn __or__(
                    &self,
                    py: pyo3::Python<'_>,
                    other: &pyo3::Bound<'_, pyo3::PyAny>,
                ) -> pyo3::PyResult<pyo3::Py<pyo3::PyAny>> {
                    if let Ok(o) = other.extract::<pyo3::PyRef<'_, $Sub>>() {
                        let inner = <$Inner>::union_subs(&self.handle, &o.handle)?;
                        return Ok(pyo3::Py::new(py, $T { inner })?.into_any());
                    }
                    Ok(py.NotImplemented())
                }
            }

            // Hand-written `.pyi` entries for the two closed blocks above.
            #[cfg(feature = "stub-gen")]
            pyo3_stub_gen::inventory::submit! {
                pyo3_stub_gen::derive::gen_methods_from_python! { $stub }
            }

            #[cfg(feature = "stub-gen")]
            pyo3_stub_gen::inventory::submit! {
                pyo3_stub_gen::derive::gen_methods_from_python! { $sub_stub }
            }
        }
    };
}

// ─── Python display methods (non-aggregate wrappers) ────────────────────────

/// Define the **three display levels** as pymethods on a `pyclass` wrapper
/// whose payload implements [`Display`](std::fmt::Display),
/// [`Debug`](std::fmt::Debug) and [`crate::dump::Dump`] — see `CONVENTIONS.md`
/// § "Three display levels":
///
/// * `__str__` → the payload's `Display`: one line, identity and key dimensions;
/// * `__repr__` → its `Debug`: counters, names, metadata, always bounded;
/// * `dump(precision, max_rows, max_cols)` → its `Dump`, printed to stdout.
///
/// The three were written out by hand on eleven wrappers, twenty-two methods
/// differing only in how the payload is reached. They live here instead, so a
/// wrapper joins the convention by calling this macro — and cannot join it
/// halfway.
///
/// Two forms depending on how the wrapper holds its payload:
/// * `handle $PyT, $field` — `$field: Handle<Sub>`, read through its guard;
/// * `value  $PyT, $field` — `$field` is an owned value (e.g. a view).
///
/// Aggregate wrappers get all three from [`impl_aggregate_pymethods`] instead.
#[cfg(feature = "python-api")]
#[macro_export]
macro_rules! impl_dump_pymethod {
    (handle $PyT:ty, $field:ident) => {
        #[cfg_attr(feature = "stub-gen", pyo3_stub_gen::derive::gen_stub_pymethods)]
        #[pyo3::pymethods]
        impl $PyT {
            /// One-line summary (first display level): identity and key
            /// dimensions, never any content.
            fn __str__(&self) -> pyo3::PyResult<String> {
                Ok(format!("{}", *self.$field.read()))
            }

            /// Structure (second display level): counters, names and metadata,
            /// bounded whatever the object's size — never content in bulk.
            fn __repr__(&self) -> pyo3::PyResult<String> {
                Ok(format!("{:?}", *self.$field.read()))
            }

            /// Print the full content (third display level) to stdout: values /
            /// topology, beyond `repr`'s bounded structure. Returns nothing.
            #[pyo3(signature = (precision=3, max_rows=20, max_cols=12))]
            fn dump(
                &self,
                py: pyo3::Python<'_>,
                precision: usize,
                max_rows: usize,
                max_cols: usize,
            ) -> pyo3::PyResult<()> {
                let opts = $crate::dump::DumpOptions {
                    precision,
                    max_rows,
                    max_cols,
                };
                let text = $crate::dump::Dump::render(&*self.$field.read(), &opts);
                $crate::dump::py_print(py, &text)
            }
        }
    };
    (value $PyT:ty, $field:ident) => {
        #[cfg_attr(feature = "stub-gen", pyo3_stub_gen::derive::gen_stub_pymethods)]
        #[pyo3::pymethods]
        impl $PyT {
            /// One-line summary (first display level): identity and key
            /// dimensions, never any content.
            fn __str__(&self) -> pyo3::PyResult<String> {
                Ok(format!("{}", self.$field))
            }

            /// Structure (second display level): counters, names and metadata,
            /// bounded whatever the object's size — never content in bulk.
            fn __repr__(&self) -> pyo3::PyResult<String> {
                Ok(format!("{:?}", self.$field))
            }

            /// Print the full content (third display level) to stdout: values /
            /// topology, beyond `repr`'s bounded structure. Returns nothing.
            #[pyo3(signature = (precision=3, max_rows=20, max_cols=12))]
            fn dump(
                &self,
                py: pyo3::Python<'_>,
                precision: usize,
                max_rows: usize,
                max_cols: usize,
            ) -> pyo3::PyResult<()> {
                let opts = $crate::dump::DumpOptions {
                    precision,
                    max_rows,
                    max_cols,
                };
                let text = $crate::dump::Dump::render(&self.$field, &opts);
                $crate::dump::py_print(py, &text)
            }
        }
    };
}

/// `==` and `hash` by **identity** for a Python wrapper whose `handle` member is
/// a [`crate::handle::Handle`]:
/// two Python objects are equal when they wrap the same object
/// ([`crate::handle::Handle::same_object`]), whatever their content, and hash
/// alike ([`crate::handle::Handle::id`]) — so that a subspace, a mesh zone or a
/// `Coords` can key a dictionary. Each access to such an object builds a new
/// Python wrapper around the same handle: without this, `fes[0] == fes[0]` would
/// be false. An object of another class is equal to none (pyo3 answers
/// `NotImplemented` when `other` is not of this class).
///
/// Not for fields, whose `==` compares values, nor for aggregates, which are no
/// handles.
#[cfg(feature = "python-api")]
#[macro_export]
macro_rules! impl_identity_pymethods {
    ($PyT:ty) => {
        #[cfg_attr(feature = "stub-gen", pyo3_stub_gen::derive::gen_stub_pymethods)]
        #[pyo3::pymethods]
        impl $PyT {
            /// `a == b`: the same object, not merely the same content.
            fn __eq__(&self, other: pyo3::PyRef<'_, Self>) -> bool {
                self.handle.same_object(&other.handle)
            }

            /// The hash of the object's identity, consistent with `==`.
            fn __hash__(&self) -> u64 {
                self.handle.id() as u64
            }
        }
    };
}

// ─── Unified aggregate macro ────────────────────────────────────────────────

/// Derive a complete `Aggregate` implementation for a struct whose only
/// collection field is named `subs: Vec<Handle<Sub>>`.
///
/// # Struct precondition
///
/// The struct `$T` **must** have a field named `subs: Vec<Handle<$Sub>>`.
/// The name `subs` is hardcoded by this macro.
///
/// Access goes through the [`Aggregate`] trait (generic, no per-type
/// aliases): `len()`, `is_empty()`, `get(i)`, `add_sub(h)`, `iter()`,
/// `unit()`, `union()`/`union_sub()`, plus `Index`/`IntoIterator` and the
/// `union_subs(a, b)` constructor from [`crate::impl_aggregate_std_traits`].
/// The `$sub` snake-name is still passed (it names the sub in docs/call
/// sites) but no longer generates methods.
///
/// An optional trailing `{ … }` block is forwarded verbatim into the
/// `impl Aggregate` body to override default methods (`sub_coords`,
/// `check_push`, `display_extra`, …).
///
/// # Usage
/// ```text
/// impl_aggregate!(Mesh, SubMesh, submesh, "submesh(es)", {
///     fn sub_coords(sub: &SubMesh) -> Option<Handle<Coords>> { … }
///     fn display_extra(&self) -> Option<String> { … }
/// });
/// impl_aggregate!(Model, SubModel, sub_model, "sub-model(s)");
/// ```
///
/// ```
/// # use pyrucast::aggregate::Aggregate;
/// # use pyrucast::atoms::{ElementType, Node};
/// # use pyrucast::containers::mesh::{Mesh, SubMesh};
/// # use pyrucast::coords::Coords;
/// # use pyrucast::handle::Handle;
/// # let coords = Handle::new(Coords::new(2).unwrap());
/// # let n: Vec<Node> = [[0.0, 0.0], [1.0, 0.0]]
/// #     .iter().map(|p| Node::create_in(coords.clone(), p).unwrap()).collect();
/// # let mut sm = SubMesh::new(coords.clone(), ElementType::SEG2);
/// # sm.add_cell(&[n[0].id(), n[1].id()])?;
/// // What the macro gives every aggregate, with no per-type alias: the same
/// // vocabulary for meshes, fields, models and
/// // matrices.
/// let m = Mesh::from_submesh(sm);
/// assert_eq!(m.len(), 1);
/// assert!(!m.is_empty());
/// assert!(m.unit().is_ok());        // the shortcut of the one-zone case
/// assert_eq!(m.iter().count(), 1);
/// assert_eq!(m.union(&m)?.len(), 1); // deduplicated by handle
/// # Ok::<(), pyrucast::PyrucastError>(())
/// ```
#[macro_export]
macro_rules! impl_aggregate {
    // Without Aggregate overrides.
    ($T:ty, $Sub:ty, $sub:ident, $name:literal) => {
        $crate::impl_aggregate!($T, $Sub, $sub, $name, {});
    };
    // With Aggregate overrides (check_push, display_extra, …).
    ($T:ty, $Sub:ty, $sub:ident, $name:literal, { $($override:tt)* }) => {
        $crate::paste::paste! {
            impl $crate::aggregate::Aggregate for $T {
                type Sub = $Sub;
                fn items(&self) -> &[$crate::handle::Handle<$Sub>] { &self.subs }
                fn items_mut(&mut self) -> &mut Vec<$crate::handle::Handle<$Sub>> {
                    &mut self.subs
                }
                fn type_name() -> &'static str { stringify!($T) }
                fn sub_display_name() -> &'static str { $name }
                $($override)*
            }

            $crate::impl_aggregate_std_traits!($T);
        }
    };
}

// ─── Std-trait macro ────────────────────────────────────────────────────────

/// Generate `Index`, `IntoIterator`, `fmt::Debug`, `fmt::Display`, and the
/// `T::union_subs(a, b)` constructor (`sub | sub`, returning `Result<T>`)
/// for a concrete type that implements [`Aggregate`].
///
/// # Usage
/// ```
/// use pyrucast::aggregate::Aggregate;
/// use pyrucast::handle::Handle;
///
/// #[derive(Debug)]
/// struct Item(u32);
///
/// #[derive(Default)]
/// struct Bag { items: Vec<Handle<Item>> }
///
/// impl Aggregate for Bag {
///     type Sub = Item;
///     fn items(&self) -> &[Handle<Item>] { &self.items }
///     fn items_mut(&mut self) -> &mut Vec<Handle<Item>> { &mut self.items }
///     fn type_name() -> &'static str { "Bag" }
/// }
///
/// pyrucast::impl_aggregate_std_traits!(Bag);
///
/// let (a, b) = (Handle::new(Item(1)), Handle::new(Item(2)));
/// let bag = Bag::union_subs(&a, &b)?;                          // `sub | sub`
/// assert_eq!(bag[1].read().0, 2);                               // Index
/// let mut total = 0;
/// for h in &bag { total += h.read().0; }                        // IntoIterator for &Bag
/// assert_eq!(total, 3);
/// assert!(bag.to_string().starts_with("Bag: 2 item(s)"));     // Display
/// assert!(format!("{bag:?}").starts_with("Bag { count: 2"));  // Debug
/// assert_eq!(Bag::union_subs(&a, &a)?.len(), 1);              // deduplicated by handle
/// # Ok::<(), pyrucast::PyrucastError>(())
/// ```
#[macro_export]
macro_rules! impl_aggregate_std_traits {
    ($T:ty) => {
        impl std::ops::Index<usize> for $T {
            type Output = $crate::handle::Handle<<$T as $crate::aggregate::Aggregate>::Sub>;
            fn index(&self, idx: usize) -> &Self::Output {
                &$crate::aggregate::Aggregate::items(self)[idx]
            }
        }

        impl<'a> IntoIterator for &'a $T {
            type Item = &'a $crate::handle::Handle<<$T as $crate::aggregate::Aggregate>::Sub>;
            type IntoIter = std::slice::Iter<
                'a,
                $crate::handle::Handle<<$T as $crate::aggregate::Aggregate>::Sub>,
            >;
            fn into_iter(self) -> Self::IntoIter {
                $crate::aggregate::Aggregate::iter(self)
            }
        }

        impl std::fmt::Debug for $T {
            fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                // `summary` picks up what `Display` adds as a suffix (the cell total, a
                // matrix's dimensions…): without it, the structure would say **less** than
                // the summary, and the gradation of the three levels would be inverted.

                let extra = <$T as $crate::aggregate::Aggregate>::display_extra(self);
                let extra = extra.as_deref().map(|e| e.trim_start_matches(", "));
                let mut s = f.debug_struct(<$T as $crate::aggregate::Aggregate>::type_name());
                s.field("count", &$crate::aggregate::Aggregate::len(self));
                if let Some(extra) = extra {
                    s.field("summary", &$crate::aggregate::Unquoted(extra));
                }
                s.field(
                    "items",
                    &$crate::aggregate::DebugItems($crate::aggregate::Aggregate::items(self)),
                )
                .finish()
            }
        }

        impl std::fmt::Display for $T {
            fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                write!(
                    f,
                    "{}: {} {}",
                    <$T as $crate::aggregate::Aggregate>::type_name(),
                    $crate::aggregate::Aggregate::len(self),
                    <$T as $crate::aggregate::Aggregate>::sub_display_name(),
                )?;
                // The zones' identifiers — what the user handles.
                // Elided beyond three: the summary stays bounded whatever the object
                // (`CONVENTIONS.md` § "Three display levels"); 300 zones would
                // give a line of 2,700 characters.
                let items = $crate::aggregate::Aggregate::items(self);
                if !items.is_empty() {
                    f.write_str(" [")?;
                    for (i, h) in items.iter().take(3).enumerate() {
                        if i > 0 {
                            f.write_str(", ")?;
                        }
                        write!(f, "#{:x}", h.tag())?;
                    }
                    if items.len() > 3 {
                        write!(f, ", … +{}", items.len() - 3)?;
                    }
                    f.write_str("]")?;
                }
                if let Some(extra) = $crate::aggregate::Aggregate::display_extra(self) {
                    f.write_str(&extra)?;
                }
                Ok(())
            }
        }

        // `union` / `union_sub` / `union_sub_first` (aggregate | aggregate,
        // aggregate | sub, sub | aggregate) are default methods on the
        // `Aggregate` trait. Only `sub | sub`
        // needs a generated builder here: a sub-handle alone cannot name
        // its parent aggregate type, so we hang the constructor on `$T`.
        impl $T {
            /// Build the aggregate that is the union of two sub-objects
            /// (first-seen order, deduplicated by handle, then finalized).
            /// Backs Python's `sub | sub`.
            ///
            /// ```
            /// # use pyrucast::aggregate::Aggregate;
            /// # use pyrucast::atoms::{ElementType, Node};
            /// # use pyrucast::containers::mesh::{Mesh, SubMesh};
            /// # use pyrucast::coords::Coords;
            /// # use pyrucast::handle::Handle;
            /// # let coords = Handle::new(Coords::new(2).unwrap());
            /// # let n: Vec<Node> = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]
            /// #     .iter().map(|p| Node::create_in(coords.clone(), p).unwrap()).collect();
            /// # let mesh_of = |t| {
            /// #     let mut sm = SubMesh::new(coords.clone(), t);
            /// #     sm.add_cell(&[n[0].id(), n[1].id()]).unwrap();
            /// #     Handle::new(sm)
            /// # };
            /// # let (a, b) = (mesh_of(ElementType::SEG2), mesh_of(ElementType::SEG2));
            /// // Two sub-objects alone cannot name their aggregate: the constructor is
            /// // carried by the aggregate type.
            /// let m = Mesh::union_subs(&a, &b)?;
            /// assert_eq!(m.len(), 2);
            ///
            /// // The same sub-object twice counts once: deduplication goes **by
            /// // handle**, not by content.
            /// assert_eq!(Mesh::union_subs(&a, &a)?.len(), 1);
            /// # Ok::<(), pyrucast::PyrucastError>(())
            /// ```
            pub fn union_subs(
                a: &$crate::handle::Handle<<$T as $crate::aggregate::Aggregate>::Sub>,
                b: &$crate::handle::Handle<<$T as $crate::aggregate::Aggregate>::Sub>,
            ) -> $crate::error::Result<$T> {
                use $crate::aggregate::Aggregate;
                let mut first = <$T as ::std::default::Default>::default();
                first.add_sub(a.clone())?;
                first.union_sub(b)
            }
        }
    };
}

// ─── Aggregate Dump macro ────────────────────────────────────────────────────

/// Derive [`crate::dump::Dump`] for an [`Aggregate`] whose `Sub` is itself
/// `Dump`: the one-line `Display` summary, then each sub-object's full `dump`
/// indented under a `── [i] ──` marker.
///
/// Kept separate from [`crate::impl_aggregate_std_traits`] so aggregates with a
/// non-generic content layout (e.g. `Matrix`, dumped as a single global grid)
/// can hand-write their own `Dump` instead.
///
/// # Usage
/// ```
/// # use pyrucast::aggregate::Aggregate;
/// # use pyrucast::handle::Handle;
/// use pyrucast::dump::{Dump, DumpOptions};
/// # #[derive(Debug)]
/// # struct Item(u32);
/// # #[derive(Default)]
/// # struct Bag { items: Vec<Handle<Item>> }
/// # impl Aggregate for Bag {
/// #     type Sub = Item;
/// #     fn items(&self) -> &[Handle<Item>] { &self.items }
/// #     fn items_mut(&mut self) -> &mut Vec<Handle<Item>> { &mut self.items }
/// #     fn type_name() -> &'static str { "Bag" }
/// # }
/// # pyrucast::impl_aggregate_std_traits!(Bag);
///
/// impl Dump for Item {
///     fn render(&self, _: &DumpOptions) -> String { format!("item {}", self.0) }
/// }
/// pyrucast::impl_aggregate_dump!(Bag);
///
/// # let bag = Bag::union_subs(&Handle::new(Item(1)), &Handle::new(Item(2)))?;
/// let text = bag.render(&DumpOptions::default());
/// assert!(text.contains("── [0]") && text.contains("  item 1"));
/// # Ok::<(), pyrucast::PyrucastError>(())
/// ```
#[macro_export]
macro_rules! impl_aggregate_dump {
    ($T:ty) => {
        impl $crate::dump::Dump for $T {
            fn render(&self, opts: &$crate::dump::DumpOptions) -> String {
                let mut out = format!("{self}\n");
                for (i, h) in $crate::aggregate::Aggregate::items(self).iter().enumerate() {
                    let body = $crate::dump::Dump::render(&*h.read(), opts);
                    // The zone's handle on the separator: two successive `dump` then say whether
                    // `[0]` is the same object.
                    out.push_str(&format!("── [{i}] {h} ──\n"));
                    for line in body.lines() {
                        out.push_str("  ");
                        out.push_str(line);
                        out.push('\n');
                    }
                }
                out
            }
        }
    };
}

// ─── Tests ──────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use crate::handle::Handle;
    use serde::{Deserialize, Serialize};

    #[derive(Serialize, Deserialize)]
    struct Item(u32);

    #[derive(Default)]
    struct Bag {
        items: Vec<Handle<Item>>,
    }
    impl Aggregate for Bag {
        type Sub = Item;
        fn items(&self) -> &[Handle<Item>] {
            &self.items
        }
        fn items_mut(&mut self) -> &mut Vec<Handle<Item>> {
            &mut self.items
        }
        fn type_name() -> &'static str {
            "Bag"
        }
    }

    #[test]
    fn empty_bag_is_empty() {
        let b = Bag::default();
        assert_eq!(b.len(), 0);
        assert!(b.is_empty());
        assert!(b.get(0).is_err());
    }

    #[test]
    fn push_then_get() {
        let mut b = Bag::default();
        b.push(Handle::new(Item(1)));
        b.push(Handle::new(Item(2)));
        b.push(Handle::new(Item(3)));
        assert_eq!(b.len(), 3);
        let h = b.get(1).unwrap();
        assert_eq!(h.read().0, 2);
    }

    #[test]
    fn add_subs_concatenates_without_deduplicating() {
        let shared = Handle::new(Item(2));
        let mut a = Bag::default();
        a.push(Handle::new(Item(1)));
        a.push(shared.clone());
        let mut b = Bag::default();
        b.push(shared.clone()); // already held by `a`: kept all the same
        b.push(Handle::new(Item(3)));

        a.add_subs(&b).unwrap();

        let collected: Vec<u32> = a.iter().map(|h| h.read().0).collect();
        assert_eq!(collected, vec![1, 2, 2, 3]);
        // Handles are shared, not deep-copied.
        assert!(a.get(2).unwrap().same_object(&shared));
        // The source aggregate is untouched.
        assert_eq!(b.len(), 2);
    }

    #[test]
    fn iter_walks_in_order() {
        let mut b = Bag::default();
        b.push(Handle::new(Item(10)));
        b.push(Handle::new(Item(20)));
        let collected: Vec<u32> = b.iter().map(|h| h.read().0).collect();
        assert_eq!(collected, vec![10, 20]);
    }

    #[test]
    fn out_of_bounds_message_includes_len() {
        let b = Bag::default();
        let err = b.get(5).unwrap_err();
        let msg = format!("{}", err);
        assert!(msg.contains("out of bounds"));
        assert!(msg.contains("len=0"));
    }

    #[test]
    fn unit_returns_sole_handle_or_errors() {
        let mut b = Bag::default();
        assert!(b.unit().is_err()); // empty → error
        b.push(Handle::new(Item(7)));
        let h = b.unit().unwrap();
        assert_eq!(h.read().0, 7);
        b.push(Handle::new(Item(8)));
        assert!(b.unit().is_err()); // two → error
    }

    #[test]
    fn union_sub_first_mirrors_union_sub() {
        let mut b = Bag::default();
        b.push(Handle::new(Item(1)));
        b.push(Handle::new(Item(2)));
        let h = Handle::new(Item(3));

        let appended = b.union_sub(&h).unwrap();
        let prepended = b.union_sub_first(&h).unwrap();
        let values = |bag: &Bag| -> Vec<u32> { bag.iter().map(|h| h.read().0).collect() };
        assert_eq!(values(&appended), vec![1, 2, 3]);
        assert_eq!(values(&prepended), vec![3, 1, 2]);

        // A sub already held is not duplicated — it just moves to the front.
        let already = b.get(1).unwrap();
        assert_eq!(values(&b.union_sub_first(&already).unwrap()), vec![2, 1]);
    }

    #[test]
    fn normalize_negative_index() {
        assert_eq!(normalize_index(0, 3), Some(0));
        assert_eq!(normalize_index(2, 3), Some(2));
        assert_eq!(normalize_index(-1, 3), Some(2));
        assert_eq!(normalize_index(-3, 3), Some(0));
        assert_eq!(normalize_index(-4, 3), None);
        assert_eq!(normalize_index(3, 3), None);
        assert_eq!(normalize_index(0, 0), None);
    }
}
