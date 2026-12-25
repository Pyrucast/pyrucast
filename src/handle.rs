//! Object handles — pyrucast's "object pile", cast3m-style.
//!
//! Every object the user manipulates lives behind a [`Handle<T>`]: a counted,
//! cheaply cloned reference carrying its own lock. There is no session to pass
//! around and no global registry — a handle *is* the object's address, and the
//! object dies with the last handle that names it.
//!
//! ```text
//! Handle<T>  =  Arc<RwLock<T>>  +  Arc<AtomicUsize>  +  the API we want on it
//!               the object         its open views
//! ```
//!
//! # Guarantees
//!
//! - **Counted.** `Clone` shares, `Drop` releases; when the last handle goes,
//!   the value is dropped — running its own `Drop`, so side effects such as
//!   `SubMesh` releasing its nodes inside the `Coords` happen exactly once.
//! - **Always valid.** A handle cannot outlive its object: holding one keeps
//!   the object alive. There is no stale handle, no generation to check, and
//!   [`Handle::read`] / [`Handle::write`] cannot fail.
//! - **Identity is the pointer.** [`Handle::same_object`] answers « are these
//!   two references the same object? » — the basis of the aggregates' union.
//!
//! # Why not a slab of numbered slots
//!
//! A registry of numbered slots — one slab per type, a generation per slot, a
//! hand-written refcount — would duplicate what `Arc` already does: the count
//! is the `Arc`'s, and a handle cannot outlive its object, so there is no
//! stale number for a generation to catch.
//!
//! What such a registry adds is **enumeration** (« list every live mesh ») and
//! a **stable number** per object; pyrucast offers neither. Every object is
//! created through [`Handle::new`], the one place where a `Vec<Weak<_>>` would
//! register them if enumeration were needed.
//!
//! # Concurrency
//!
//! Locking is **per object**: each handle carries its own
//! [`parking_lot::RwLock`]. [`Handle::read`] returns a shared guard (many
//! concurrent readers), [`Handle::write`] an exclusive one. Guards are *owned*
//! (`'static`): they can be returned from functions and stored in structs, so
//! operators read the data **in place** instead of copying it out.
//!
//! Three usage rules apply, and the compiler checks none of them:
//!
//! - **Do not take a second guard on an object the same thread already holds,
//!   even for reading.** The lock is not reentrant, and it is task-fair: a
//!   writer that starts waiting between the two guards makes the second reader
//!   wait for it, while it waits for the first reader — forever.
//! - **Nest locks in one order**: the fields, then the FE subspace, then the
//!   `SubMesh`, then its `Coords`, never the reverse. Two operations that nest
//!   the same two locks in opposite orders wait for each other as soon as a
//!   writer waits on both. The drivers of [`crate::models::kernel`] hold to it by
//!   their signature: they receive the fields borrowed, already locked by their
//!   caller, and lock the geometry themselves.
//! - **Hold several zones of fields through one `ReadGuards`**, whether they
//!   belong to one field or to several. It locks them by increasing address:
//!   two threads that each held the zone the other wants next, with a writer
//!   waiting on both, would wait forever.
//!
//! Apart from that, distinct objects are independent.
//!
//! # Lending to an outside reader
//!
//! A numpy array or a `memoryview` reads an object's memory through a raw
//! pointer and holds no guard: it lives as long as its Python variable, and no
//! call bounds that. [`Handle::lend`] counts such a reader, one [`Loan`] per
//! open view, and [`Handle::write_checked`] refuses to write while one is open
//! ([`PyrucastError::Lent`]). The two levels answer a conflict differently: the
//! lock **waits** for a Rust guard, which ends with its call; the count
//! **refuses**, since a view may never end.
//!
//! [`Handle::write`] stays infallible, for the objects no view can hold: an
//! object its function has just built, a type that is never lent.
//!
//! # Example
//!
//! ```
//! use pyrucast::handle::Handle;
//!
//! #[derive(Debug, PartialEq)]
//! struct Points(Vec<f64>);
//!
//! let h = Handle::new(Points(vec![1.0, 2.0]));
//! h.write().0.push(3.0);
//! assert_eq!(h.read().0.len(), 3);
//!
//! // A clone names the same object.
//! let g = h.clone();
//! assert!(g.same_object(&h));
//! ```

use crate::error::{PyrucastError, Result};
use parking_lot::lock_api::{ArcRwLockReadGuard, ArcRwLockWriteGuard};
use parking_lot::{RawRwLock, RwLock};
use std::fmt;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

/// Shared (read) access to an object, returned by [`Handle::read`].
///
/// Owned (`'static`): it can be returned from a function and stored in a
/// struct. Dereferences to `&T`; the lock is released when the guard goes out
/// of scope. The guard holds the object itself alive, so it may outlive every
/// handle it came from.
///
/// ```
/// # use pyrucast::coords::Coords;
/// # use pyrucast::handle::Handle;
/// # let handle = Handle::new(Coords::new(2).unwrap());
/// // The lock covers **this object alone**, and lasts as long as the guard.
/// let lu = handle.read();
/// // Another thread reads meanwhile: readers do not wait for one another.
/// let autre = handle.clone();
/// let dim = std::thread::spawn(move || autre.read().dim()).join().unwrap();
/// assert_eq!(lu.dim(), dim);
/// ```
pub type ReadGuard<T> = ArcRwLockReadGuard<RawRwLock, T>;

/// Read guards on several objects at once, indexed by the position of their
/// handle in the list given to [`ReadGuards::read`].
///
/// Each distinct object is locked once, however many times the list names it,
/// and the locks are taken by increasing address: every thread takes them in
/// the same order, whatever the order of its list.
pub(crate) struct ReadGuards<T> {
    /// One guard per distinct object, by increasing address.
    guards: Vec<ReadGuard<T>>,
    /// Per handle of the list, the rank of its object in `guards`.
    ranks: Vec<usize>,
}

impl<T> ReadGuards<T> {
    pub(crate) fn read<'a>(handles: impl IntoIterator<Item = &'a Handle<T>>) -> Self
    where
        T: 'a,
    {
        let handles: Vec<&Handle<T>> = handles.into_iter().collect();
        let mut distinct = handles.clone();
        distinct.sort_unstable_by_key(|h| h.id());
        distinct.dedup_by_key(|h| h.id());
        let ranks = handles
            .iter()
            .map(|h| distinct.partition_point(|d| d.id() < h.id()))
            .collect();
        Self {
            guards: distinct.into_iter().map(Handle::read).collect(),
            ranks,
        }
    }

    /// The objects, in the order of the list.
    pub(crate) fn iter(&self) -> impl DoubleEndedIterator<Item = &T> + ExactSizeIterator {
        self.ranks.iter().map(|&k| &*self.guards[k])
    }
}

impl<T> std::ops::Index<usize> for ReadGuards<T> {
    type Output = T;

    fn index(&self, i: usize) -> &T {
        &self.guards[self.ranks[i]]
    }
}

/// Exclusive (write) access to an object, returned by [`Handle::write`].
///
/// Same ownership properties as [`ReadGuard`]; dereferences to `&mut T`.
///
/// ```
/// # use pyrucast::coords::Coords;
/// # use pyrucast::handle::Handle;
/// # let handle = Handle::new(Coords::new(2).unwrap());
/// // Writing is exclusive, for the duration of the call. Releasing it before
/// // taking a read again is what avoids the deadlock.
/// handle.write().add_node(&[0.0, 0.0])?;
/// assert_eq!(handle.read().node_count(), 1);
/// # Ok::<(), pyrucast::PyrucastError>(())
/// ```
pub type WriteGuard<T> = ArcRwLockWriteGuard<RawRwLock, T>;

/// A counted reference to an object, with its own lock.
///
/// Cloning shares the object rather than copying it — the whole point, since a
/// `SubMesh` or a `Coords` is large and shared by construction. Two handles
/// name the same object exactly when [`same_object`](Self::same_object) says
/// so.
// ANCHOR: declaration
///
/// ```
/// # use pyrucast::handle::Handle;
/// # use pyrucast::coords::Coords;
/// let h1 = Handle::new(Coords::new(2).unwrap()); // premier ticket
/// let h2 = h1.clone(); // même objet
/// assert!(h1.same_object(&h2));
/// drop(h1); // h2 tient encore l'objet
/// assert_eq!(h2.read().dim(), 2);
/// ```
pub struct Handle<T> {
    cell: Arc<RwLock<T>>,
    /// Open buffer views on the object (numpy arrays, memoryviews): see
    /// [`Handle::lend`]. A second allocation, because `read_arc` and
    /// `write_arc` want the `Arc<RwLock<T>>` alone.
    loans: Arc<AtomicUsize>,
}
// ANCHOR_END: declaration

impl<T> Handle<T> {
    /// Take ownership of `value` and hand back the first reference to it.
    ///
    /// **The single funnel through which objects are created.** Keeping it that
    /// way is what would make a future registry — for enumeration, or a
    /// whole-session save — a change to one function rather than a hunt through
    /// every construction site.
    ///
    /// ```
    /// # use pyrucast::handle::Handle;
    /// # use pyrucast::coords::Coords;
    /// let h = Handle::new(Coords::new(2).unwrap());
    /// assert_eq!(h.read().dim(), 2);
    /// ```
    pub fn new(value: T) -> Self {
        Self {
            cell: Arc::new(RwLock::new(value)),
            loans: Arc::new(AtomicUsize::new(0)),
        }
    }

    /// Shared access. Blocks while a writer holds the object.
    ///
    /// Infallible: holding `self` guarantees the object is there.
    ///
    /// ```
    /// # use pyrucast::handle::Handle;
    /// # use pyrucast::coords::Coords;
    /// let h = Handle::new(Coords::new(2).unwrap());
    /// let g = h.read(); // verrou lecture, relâché à la fin de portée
    /// assert_eq!(g.dim(), 2);
    /// // Plusieurs lecteurs coexistent.
    /// assert_eq!(h.read().dim(), 2);
    /// ```
    pub fn read(&self) -> ReadGuard<T> {
        self.cell.read_arc()
    }

    /// Exclusive access. Blocks while any other guard holds the object.
    ///
    /// Infallible, for the same reason as [`read`](Self::read). It is meant for
    /// the objects no buffer view can hold — an object its function has just
    /// built, a type that is never lent; an object a view may be reading is
    /// written through [`write_checked`](Self::write_checked). A debug build
    /// asserts the object is not lent.
    ///
    /// ```
    /// # use pyrucast::handle::Handle;
    /// # use pyrucast::coords::Coords;
    /// let h = Handle::new(Coords::new(2).unwrap());
    /// let id = h.write().add_node(&[0.0, 0.0]).unwrap(); // verrou le temps de l'appel
    /// assert_eq!(h.read().node_count(), 1);
    /// # let _ = id;
    /// ```
    pub fn write(&self) -> WriteGuard<T> {
        debug_assert!(
            self.loans.load(Ordering::Acquire) == 0,
            "write() on a lent object: an object a buffer view may read is written \
             through write_checked()"
        );
        self.cell.write_arc()
    }

    /// Exclusive access that **refuses while a buffer view is open** on the
    /// object.
    ///
    /// Blocks like [`write`](Self::write) while a Rust guard holds the object,
    /// then reads the count of open views under the write lock: with no view,
    /// the guard is returned; with `n` views, the guard is dropped and the call
    /// fails. Reading the count under the lock is what keeps a view from
    /// opening between the check and the write: [`lend`](Self::lend) takes the
    /// read lock to count.
    ///
    /// # Errors
    ///
    /// [`PyrucastError::Lent`]`(n)` while `n` views read the object.
    ///
    /// ```
    /// # use pyrucast::handle::Handle;
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::PyrucastError;
    /// let h = Handle::new(Coords::new(2).unwrap());
    /// let view = h.lend(); // a numpy array starts reading the object
    /// assert!(matches!(h.write_checked(), Err(PyrucastError::Lent(1))));
    /// drop(view); // the array is gone
    /// h.write_checked()?.add_node(&[0.0, 0.0])?;
    /// # Ok::<(), PyrucastError>(())
    /// ```
    pub fn write_checked(&self) -> Result<WriteGuard<T>> {
        let guard = self.cell.write_arc();
        match self.loans.load(Ordering::Acquire) {
            0 => Ok(guard),
            n => Err(PyrucastError::Lent(n)),
        }
    }

    /// Open one loan: an outside reader (a buffer view) starts reading the
    /// object's memory. The count goes up by one, and down by one when the
    /// returned [`Loan`] is dropped; [`write_checked`](Self::write_checked)
    /// refuses in between.
    ///
    /// This is the only way to raise the count, and a [`Loan`] the only way to
    /// lower it, so every decrement has had its increment. It takes the read
    /// lock to count, which orders it with `write_checked`: a view opens before
    /// a write starts, or after it ends. Like [`read`](Self::read), it must not
    /// be called while the same thread holds a guard on the object.
    ///
    /// ```
    /// # use pyrucast::handle::Handle;
    /// # use pyrucast::coords::Coords;
    /// let h = Handle::new(Coords::new(2).unwrap());
    /// let a = h.lend();
    /// let b = h.clone().lend(); // a clone names the same object, hence the same loans
    /// assert!(h.write_checked().is_err());
    /// drop(a);
    /// assert!(h.write_checked().is_err()); // `b` still reads
    /// drop(b);
    /// assert!(h.write_checked().is_ok());
    /// ```
    pub fn lend(&self) -> Loan<T> {
        let _ordered = self.cell.read();
        self.loans.fetch_add(1, Ordering::AcqRel);
        Loan {
            handle: self.clone(),
        }
    }

    /// Whether two handles name the **same object**.
    ///
    /// Identity, not equality: this is what lets an aggregate's union skip a
    /// sub it already holds, and what tells a field that its support is the
    /// mesh it was handed.
    ///
    /// ```
    /// # use pyrucast::handle::Handle;
    /// # use pyrucast::coords::Coords;
    /// let a = Handle::new(Coords::new(2).unwrap());
    /// let b = a.clone(); // même objet, ticket de plus
    /// let c = Handle::new(Coords::new(2).unwrap()); // objet distinct, contenu égal
    /// assert!(a.same_object(&b));
    /// assert!(!a.same_object(&c));
    /// ```
    pub fn same_object(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.cell, &other.cell)
    }

    /// `true` when this is the **only** handle on the object — nothing else can
    /// observe a mutation made through it.
    ///
    /// The one licence to modify a shared object in place instead of rebuilding
    /// it: an owner holding the sole handle knows no other holder exists, so the
    /// side effect a shared object would suffer cannot happen. Used by the
    /// matrix scalar operators, which rebuild a block rather than rescale it
    /// (see [`crate::containers::matrix`]) — except when this says the block
    /// belongs to no one else.
    ///
    /// Sound to act on: a second handle can only be made by cloning an existing
    /// one, so an answer of `true` cannot be invalidated by another thread while
    /// the caller holds `self`. The converse is a snapshot — `false` may turn
    /// stale the instant another holder drops its handle — which only ever costs
    /// a copy that was not strictly needed.
    ///
    /// ```
    /// # use pyrucast::handle::Handle;
    /// # use pyrucast::coords::Coords;
    /// let a = Handle::new(Coords::new(2).unwrap());
    /// assert!(a.is_sole_owner()); // personne d'autre ne le tient
    /// let b = a.clone();
    /// assert!(!a.is_sole_owner()); // b l'observerait
    /// drop(b);
    /// assert!(a.is_sole_owner()); // de nouveau seul
    /// ```
    pub fn is_sole_owner(&self) -> bool {
        Arc::strong_count(&self.cell) == 1
    }

    /// An opaque identity, hashable and comparable — for use as a map key when
    /// grouping by object.
    ///
    /// Two handles give the same `id` exactly when they name the same object.
    /// Like the tag shown by [`fmt::Display`], it is an **address**: unique
    /// among objects alive at the same instant, and reused once an object is
    /// gone. Safe to key a table built and consumed within one operation; not a
    /// durable identity to store or write to a file.
    ///
    /// ```
    /// # use pyrucast::handle::Handle;
    /// # use pyrucast::coords::Coords;
    /// let a = Handle::new(Coords::new(2).unwrap());
    /// assert_eq!(a.id(), a.clone().id()); // stable pour un même objet
    /// ```
    pub fn id(&self) -> usize {
        Arc::as_ptr(&self.cell) as *const () as usize
    }

    /// The object's address, as the short tag shown by [`fmt::Display`].
    ///
    /// Distinguishes objects **alive at the same instant** — which is what a
    /// human comparing two lines of output needs. It is *not* a durable
    /// identity: an address is reused once the object is gone, so two entries
    /// bearing the same tag in a log written over time may be two different
    /// objects.
    ///
    /// Public so a holder can name its sub-objects without recomputing the tag:
    /// an aggregate's `Display` lists `[#7f3a2c, …]`, where repeating the type
    /// of every zone would say nothing that `submesh(es)` has not already said.
    ///
    /// ```
    /// # use pyrucast::handle::Handle;
    /// # use pyrucast::coords::Coords;
    /// let a = Handle::new(Coords::new(2).unwrap());
    /// // The address's low 24 bits: short enough to read at a glance, wide enough
    /// // to tell apart objects alive together.
    /// assert_eq!(a.tag(), a.id() & 0xff_ffff);
    /// assert_eq!(a.tag(), a.clone().tag()); // stable pour un même objet
    /// ```
    pub fn tag(&self) -> usize {
        self.id() & 0xff_ffff
    }
}

impl<T> Clone for Handle<T> {
    /// Written out rather than derived: `#[derive(Clone)]` would demand
    /// `T: Clone`, when cloning a handle never touches the object.
    fn clone(&self) -> Self {
        Self {
            cell: self.cell.clone(),
            loans: self.loans.clone(),
        }
    }
}

/// One open loan of an object to an outside reader, returned by
/// [`Handle::lend`]; dropping it ends the loan.
///
/// It holds a handle on the object, so the object outlives every reader it
/// was lent to. It is not `Clone`: its `Drop` runs once, so each decrement of
/// the count has had its increment. The Python buffer views keep one until
/// CPython releases them.
///
/// ```
/// # use pyrucast::handle::Handle;
/// # use pyrucast::coords::Coords;
/// let h = Handle::new(Coords::new(2).unwrap());
/// let loan = h.lend();
/// drop(h); // the loan alone keeps the object alive
/// drop(loan); // and the object goes with it
/// ```
pub struct Loan<T> {
    handle: Handle<T>,
}

impl<T> Drop for Loan<T> {
    /// The count goes down without a lock: a reader that leaves never races a
    /// write, at worst a `write_checked` running at that instant still sees it.
    fn drop(&mut self) {
        self.handle.loans.fetch_sub(1, Ordering::Release);
    }
}

/// Short, lock-free view: `<SubMesh #7f3a2c>`.
///
/// Deliberately does **not** read the object. Printing a handle must stay free
/// — a `SubMesh` holds a connectivity of millions of entries, and a handle may
/// well be formatted while a write guard is held on it, which reading would
/// deadlock.
impl<T> fmt::Display for Handle<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let short = std::any::type_name::<T>()
            .rsplit("::")
            .next()
            .unwrap_or("?");
        write!(f, "<{} #{:x}>", short, self.tag())
    }
}

/// Same short view as [`fmt::Display`] — `<SubMesh #7f3a2c>`.
///
/// The two agree on purpose: a `Debug` of a container prints one handle per
/// member and per zone, and spelling the module path out at each would repeat
/// what the member's own name already says.
impl<T> fmt::Debug for Handle<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(self, f)
    }
}

/// Run each operation in a loop on a thread of its own, while one writer per
/// object of `written` keeps taking its lock: fails when they have not all made
/// their turns in a minute. An operation goes on until the last one has made
/// its own, so that they overlap to the end.
#[cfg(test)]
pub(crate) fn finish_among_writers<T: Send + Sync + 'static>(
    written: Vec<Handle<T>>,
    ops: Vec<Box<dyn Fn() + Send>>,
) {
    use std::sync::atomic::AtomicBool;
    use std::time::{Duration, Instant};
    let (done, finished) = std::sync::mpsc::channel();
    let stop = Arc::new(AtomicBool::new(false));
    for object in written {
        let stop = stop.clone();
        std::thread::spawn(move || {
            while !stop.load(Ordering::Relaxed) {
                drop(object.write());
            }
        });
    }
    let count = ops.len();
    for op in ops {
        let (done, stop) = (done.clone(), stop.clone());
        std::thread::spawn(move || {
            for _ in 0..2_000 {
                op();
            }
            done.send(()).unwrap();
            while !stop.load(Ordering::Relaxed) {
                op();
            }
        });
    }
    let limit = Instant::now() + Duration::from_secs(60);
    let all = (0..count).all(|_| {
        let left = limit.saturating_duration_since(Instant::now());
        finished.recv_timeout(left).is_ok()
    });
    stop.store(true, Ordering::Relaxed);
    assert!(all, "the operations wait for one another forever");
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[derive(Debug, PartialEq)]
    struct P(Vec<f64>);

    #[test]
    fn new_then_read() {
        let h = Handle::new(P(vec![1.0, 2.0]));
        assert_eq!(h.read().0, vec![1.0, 2.0]);
    }

    #[test]
    fn write_modifies_in_place() {
        let h = Handle::new(P(vec![]));
        h.write().0.push(7.0);
        assert_eq!(h.read().0, vec![7.0]);
    }

    #[test]
    fn clone_shares_the_object() {
        let a = Handle::new(P(vec![1.0]));
        let b = a.clone();
        assert!(a.same_object(&b));
        b.write().0.push(2.0);
        assert_eq!(a.read().0.len(), 2);
    }

    /// The infallible `write` is for objects no view holds; a debug build says
    /// so when one is written while lent.
    #[test]
    #[cfg(debug_assertions)]
    #[should_panic(expected = "write() on a lent object")]
    fn write_on_a_lent_object_is_caught_in_debug() {
        let h = Handle::new(P(vec![]));
        let _view = h.lend();
        h.write().0.push(1.0);
    }

    #[test]
    fn distinct_objects_are_not_the_same() {
        let a = Handle::new(P(vec![1.0]));
        let b = Handle::new(P(vec![1.0]));
        assert!(!a.same_object(&b), "equal contents are not one object");
    }

    static DROPPED: AtomicUsize = AtomicUsize::new(0);
    struct Counted;
    impl Drop for Counted {
        fn drop(&mut self) {
            DROPPED.fetch_add(1, Ordering::SeqCst);
        }
    }

    /// The lifetime contract: the object dies with the **last** handle, and
    /// dies once. This is what replaced the hand-written refcount, so it is the
    /// assertion that says the replacement behaves.
    #[test]
    fn the_object_dies_with_the_last_handle_and_only_then() {
        DROPPED.store(0, Ordering::SeqCst);
        let a = Handle::new(Counted);
        let b = a.clone();
        drop(a);
        assert_eq!(
            DROPPED.load(Ordering::SeqCst),
            0,
            "one handle still names it"
        );
        drop(b);
        assert_eq!(DROPPED.load(Ordering::SeqCst), 1, "exactly one drop");
    }

    /// A guard keeps the object alive on its own — an operator may hold data in
    /// place after the handle it came from is gone.
    #[test]
    fn a_guard_outlives_the_last_handle() {
        DROPPED.store(0, Ordering::SeqCst);
        let h = Handle::new(Counted);
        let g = h.read();
        drop(h);
        assert_eq!(
            DROPPED.load(Ordering::SeqCst),
            0,
            "the guard still holds it"
        );
        drop(g);
        assert_eq!(DROPPED.load(Ordering::SeqCst), 1);
    }

    /// Formatting must neither read the object nor block: here it happens while
    /// a write guard is held, which reading would deadlock.
    #[test]
    fn display_does_not_touch_the_object() {
        let h = Handle::new(P(vec![1.0]));
        let _w = h.write();
        let shown = format!("{h}");
        assert!(shown.starts_with("<P #"), "unexpected: {shown}");
    }

    #[test]
    fn concurrent_readers() {
        let h = Handle::new(P(vec![1.0, 2.0]));
        std::thread::scope(|s| {
            for _ in 0..4 {
                let h = h.clone();
                s.spawn(move || {
                    let g = h.read();
                    assert_eq!(g.0.len(), 2);
                });
            }
        });
    }
}
