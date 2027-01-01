# Conventions — API, documentation, tests and shared objects

This document settles the rules we no longer want to arbitrate case by case.

**First part, the API.** A single rule to decide whether an operation is an
inherent method of a container or a free function of the `ops/` modules, and a
single rule to project that decision onto the Python API. The goal: never again
decide "method or function?" by hand. The answer must fall out of the decision
tree below, and the Python form must be derived mechanically from the Rust form.

**Second part, documentation and tests** ("Documentation and tests", after the
first). Which kind of example lives where, what each kind of test proves, and
**who checks it**. The narrative and the decision tables are in the book, page
[Documentation and tests](book/src/developper/documentation-et-tests.md); only
the rules appear here.

**Third part, shared objects and locks** ("Shared objects and locks", after the
second). When an object may be modified, and how to lock it.

## Vocabulary

- **Container**: a type from `containers/` (`Mesh`, `SubMesh`, `NodeField`,
  `ElementField`, `Matrix`, `Model`, `FiniteElementSpace`, …). We call them
  *heavy* as opposed to scalars, component names, `NodeId`, `&[f64]` slices,
  etc.
- **Operator**: a function that consumes one or more containers and produces a
  new container (or a derived piece of data). Operators live in `ops/`, filed
  **by produced container** — `coords`, `element_field`, `evolution`, `export`,
  `field`, `finite_element_space`, `geom`, `matrix`, `measure`, `mesh`, `model`,
  `node_field`, `solver`; see "Where a free function lives" below and
  `ops/mod.rs`.

## Rust rule: method vs free function

An operation is an **inherent method** if, and only if, all three conditions
hold:

1. there is **one** container that is the obvious `self`;
2. the operation *essentially* reads/writes that container — the other
   arguments are scalars, component names, `NodeId`s, `&[f64]` slices, …
   (never a second heavy container treated as a peer);
3. it is one of:
   - an **accessor** (`node_count`, `components`, `get`, …);
   - a **mutation that preserves the container's invariant** (`set`,
     `add_cell`, …);
   - a **cheap derived view** of that single container
     (`SubMesh::to_poi1` = the nodes of the zone seen as POI1).

Otherwise, it is a **free function in `ops/<theme>`**.

### Settling the borderline cases

> **Do two heavy containers come in as peers?**
> — Yes → free function (`ops::node_field::restrict(field, mesh)`).
> — No, it only reads `self` (+ small args) → method.

And a consistency landmark: if a single-container operation belongs to a
**family** already installed in `ops/` (the meshers, the assemblers), it joins
its family even if it could technically be a method. A family of operators is
never split between `ops/` and the container `impl`s.

### Accepted exceptions

- **Operator overloads** (`Add`, `Sub`, `Mul`, `Index`, …): always trait
  `impl`s on the container, never `ops::` functions. That is the idiomatic form
  in both languages. field+scalar and field+field arithmetic goes through them
  (`a + b`), not through an `ops::field::add`.
- **Named constructors** (`from_poi1`, `lagrange1`, `with_choices`):
  associated functions / `classmethod`s. They build *their own* type → they
  stay on the type. `Matrix.block` is one in Python only: it does what Rust
  writes with `SubMatrix::new`, then `add_sub`. When that type is an **aggregate**, the constructor lives at
  the **parent** level and returns a parent — see "Aggregates: one or several,
  transparently" below.
  **The limit of the exception: a catalogue is not a constructor.** A type that
  piles up dozens of them makes them visible on every one of its instances — in
  Python a `classmethod` can also be reached from an object, and
  `m.heat_conduction(fes)` runs while silently throwing `m` away. Past the
  plural, the family is filed like any other family of operators, in the module
  of the produced container: the physics are `ops::model::*` /
  `pyrucast.model.*`, not `Model::*`.
  A type keeps one or two named constructors, not a catalogue.

## Where a free function lives: the produced container

**A module of `ops/` gathers the operators that produce the same container, and
bears its name.** An operation is filed by its **output**, never by its input:
`gradient(field, fespace)` produces an `ElementField`, so it lives in
`ops::element_field`, next to `deformation` and `interp_to_gauss` — not in
`mesh` nor in `node_field`.

| module | produces |
|---|---|
| `ops::mesh` | a `Mesh` |
| `ops::node_field` | a `NodeField` |
| `ops::element_field` | an `ElementField` |
| `ops::finite_element_space` | a `FiniteElementSpace` |
| `ops::matrix` | a `Matrix` |
| `ops::model` | a `Model` |
| `ops::evolution` | an `Evolution` |
| `ops::coords` | writes into the store, or computes in a configuration (`in_config`) |

Operators that produce **no** container escape the rule by construction; they
are filed by activity: `ops::measure` (reductions to a number), `ops::geom`
(geometric queries), `ops::export` (side effects).

A third case exists: the **generic** operator, whose product is a container —
always — but **not a determined container**. `abs` returns a `NodeField` or an
`ElementField` depending on what it is given: the rule therefore designates no
*single* module. Careful not to confuse this with two monomorphic functions of
the same family (`node_field::mask` / `element_field::mask`), which each have a
determined product and are filed normally. These polymorphic operators are filed
by **domain**: `ops::field` (element-by-element maths, and `psca`, the scalar
product at each point). They remain full-fledged free functions. The maths also
have their method on each of the four field flavours; `psca` has none, because
it is symmetric.

### The single, named exception: `solver`

`ops::solver` produces a `NodeField` and should join `ops::node_field`. It keeps
its name because **several distinct families produce a nodal field** —
differentiation, assembly, solving — and only solving is looked up by its own
name. It is the only module named after an activity while producing a
container, and it must stay that way. It also holds `eigen` and
`quadratic_eigen`, which solve too, but return a list of `Mode`s.

### Corollary: no qualifier in a function's name

A module **never** contains two operators that differ only by the container
they bear on. If that case arises, the qualifier belongs to the **module's
name**, not the function's name, and the module must be split. That is what
gives three homonymous, unambiguous merges — `mesh::consolidate`,
`node_field::consolidate`, `element_field::consolidate` — instead of three
suffixed functions in the same place. Likewise `coords::set` facing
`node_field::positions`, which reads.

### A limit of this corollary, worth knowing

The corollary moves a function's qualifier into the module's name. The remedy
only applies if the qualifier distinguishes the **output**: that is the case for
the three `consolidate`s, which produce three different containers.

`select_nodes` and `select_cells` are out of reach: both produce a `Mesh` and
therefore both live in `ops::mesh`, their qualifier distinguishing the
**input**. It cannot be moved into the module's name, since the module is fixed
by the output. The suffix therefore remains legitimate, and it is on the Python
side that the ambiguity disappears — a single `select` function that dispatches
on the type it receives. Same situation for `integral` / `integral_element`.

### Declared, or computed

A `FiniteElementSpace` or an `Evolution` is **declared** by a named constructor
on the type itself; `ops::finite_element_space` and `ops::evolution` only hold
what computes one from other containers (`restrict`, `along`).

The physics declarations of `Model` form a **catalogue**, which grows with every
physics added. That is a module's job, not a type's surface: they live in
`ops::model` (`pyrucast.model.heat_conduction(fes)`), filed by product like
everything else. Declaring rather than computing is therefore not enough to stay
on the type; the family also has to fit in one or two names.

## The verb also exposed as a method

A free function keeps its **canonical form** — it is the one that is documented
and that defines the operation. It is **additionally** exposed as a method of
its first argument if, and only if, all **three** conditions hold:

1. **the first argument is the subject** — the object being transformed, not a
   parameter nor a support;
2. **the return is a container** — otherwise there is nothing to compose, and
   `f.integral(comp, fes) -> float` brings nothing over `integral(f, comp, fes)`;
3. **the operation makes sense for every instance of the type.** This is the
   condition that costs the most and is forgotten the fastest: a method
   *promises*, it appears in the autocompletion of every object of the type.
   `u.deformation(fes)` would appear on every nodal field although it requires
   `u_x`/`u_y`/`u_z` components; `t.thermal_strain(...)` on every element field
   although it requires a temperature. These operations remain free functions
   only.

The dividing line of condition 3: a **structural precondition** is admitted
(`triangulate_surface` wants a closed contour), a requirement of **meaning
carried by component names** is not (`sigma_xx`, `u_x`, "a temperature") —
unless the name looked for is an **argument**, which makes the requirement
structural again: `divergence(field, "sigma")` promises nothing about `field`,
it says what to look for in it.

**How to test condition 3 without getting it wrong**: read the method with an
*arbitrary* receiver, not with the well-named example.
`stresses.internal_forces()` would sound right — but it is the variable's name
that would do the work. `field.internal_forces()` reveals that the *type*
promises nothing: any element field would carry the method, although it requires
the stresses. The subject is the **model**, which promises its physics, and that
is where the method lives. Compare with `field.sqrt()` or `field.mask(ge=0.0)`,
which keep their meaning on any field.

Two practical consequences:

- **An argument order that does not put the subject first is a defect to fix,
  not a reason to give up the method.**
- **A symmetric operation has no method**: `a.merge(b)` would suggest that
  order matters. `merge` is the named alias of `a | b` — the operator already
  gives the symmetric form, and that is enough.

**The method does not re-document — but it must still *show* the
documentation.** On the Rust side, its `/// See
[`mesh::skin`](fn@crate::ops::mesh::skin)` is a link: rustdoc puts the reader
one click from the full documentation. On the Python side, the `.pyi` stub has
no link mechanism at all, and a "See …" pointer stays dead text there — that is
all the IDE shows on hover.

**On the Python side, the method is therefore derived, not written by hand.**
`#[py_op(method_on = PyMesh)]`, placed on the free function, extracts the
receiver from it, copies the following arguments, amputates the
`#[pyo3(signature = …)]` of its leading entry, and **copies the documentation as
literals** — it is that copy that makes it appear in full in `help()` as in the
stub. The attribute goes **above** the others, otherwise it would no longer see
the signature it has to rewrite, and takes `name = "…"` when the name changes
between the two forms (next section). It also inherits the function's
`#[allow(…)]`: a lint waiver that holds for it holds for its method, which
carries the same arguments.

The element-by-element maths (`sqrt`, `abs`, …) are derived too, by another macro:
`define_polymorphic_pyfunction!` (`src/py/ops/field.rs`) generates the free function
and the method of the four field flavours from one text.

Only two cases are hand-written, and each for a reason that fits in one line:
a **receiver that is not a borrow** (`merge_nodes` returns the object itself,
hence `Py<Self>`), and a **method without a free function**, a canonical form in
its own right.

The **polymorphic operator** (`select`, `mask`, `project`) is not one of them. Its
method must not point back to the free function, which returns `Any`: the
receiver fixes the flavour, hence the produced type. The free function then
dispatches to **one function per flavour**, with a `PyRef<…>` subject and a
precise return, and it is on those that `#[py_op]` is placed. Each carries **its
own** documentation, written for that single receiver — a sub-field has no zones
to mention. These flavour functions are not registered in the module: the free
function remains the only entry point, and `#[pyfunction]` only serves there to
make valid the `#[pyo3(signature = …)]` that the attribute copies. Placed on a
`Bound` subject, the attribute refuses with these instructions, rather than
producing a method that would return `Any`.

### The name may change between the two forms

The full name is always "qualifier + verb"; what changes is where the qualifier
sits. The free function receives it from its **module**, the method has none and
must therefore **carry** it:

| free function | method |
|---|---|
| `matrix::stiffness(model, materials)` | `model.stiffness_matrix(materials)` |
| `matrix::mass(model, materials)` | `model.mass_matrix(materials)` |
| `matrix::tangent(...)` | `model.tangent_matrix(...)` |
| `matrix::geometric(...)` | `model.geometric_matrix(...)` |

When the output is of the subject's type, there is nothing to qualify and the
name does not move: `mesh::consolidate(m)` and `m.consolidate()`.

## Rust → Python rule: 1:1 mirror

- free function `ops::<module>::f` → Python function `pyrucast.<module>.f(...)`;
- Rust method `Type::m` → Python method `obj.m(...)`, except an accessor
  without argument that returns a **scalar** (a size, a dimension, a name, a
  flag): it becomes a Python **property**, read without parentheses
  (`mesh.cell_count`, `sub.element_type`, `submesh.is_sealed`) — Python's idiom
  for a value read off an object. An accessor returning a list or another
  object stays a method (`components()`, `coords()`, `mesh()`);
- Rust operator overload → Python dunder (`__add__`, `__getitem__`, …);
- Rust named constructor → Python `classmethod`.

No op is allowed to be a function on one side and a method on the other, nor to
change semantics between the two languages. Three exceptions, whose reasons are in
`tests/python/test_mirror_completeness.py`:

- `in_config`: a free function that takes a closure in Rust, a method of `Coords`
  used with `with` in Python, each the idiom of its language;
- `xtx` and `xty`: methods of the field traits in Rust (`Field::xtx`,
  `Field::dot_field`, and `SubField::xtx`, `SubField::dot` for one zone), because
  they are primitives shared by every field; free functions of
  `pyrucast.measure` in Python, filed with the other reductions to a number.

The `py/` wrapper does not **redesign** the API; it can only **restrict** it — see
the exception below.

### Accepted exception: low-level Rust, curated Python

A single asymmetry is tolerated between the two surfaces: **Python may hide what
builds an object by hand** (the direct constructors of the `Sub*` sub-objects,
`add_sub`, `add_subs`, the setters of a field zone), which Rust, for its part,
exposes as `pub`. In Rust, the code that builds a field fills its zones through
`&mut self` while nobody else holds them; Python only ever holds a shared one.

- **Rust side (low-level layer).** `SubMesh::new`, `SubElementField::new`,
  `SubMatrix::new`, `SubModel::heat_conduction` / `dirichlet`, … stay `pub`.
  The layer that writes the meshers, the assemblers and the parent constructors
  *must* be able to build `Sub*`s and place them behind a `Handle`; total
  control is the role of the Rust API.
- **Python side (curated surface).** `Sub*`s are **views** obtained by indexing
  the parent (`parent[i]`); they are **not constructed** directly. One builds at
  the parent level and composes with `|` (union, see "Aggregates: one or
  several" below). The unitary parent→sub coercion (`Aggregate::unit`) is the
  other face of that restriction: where an op needs a single sub-object, it is
  handed a unitary parent.

  **One `Sub*` is constructed all the same: `SubEvolution`.** A tabulated curve
  is defined by its samples alone, `SubEvolution([(t0, v0), (t1, v1), …])`: it
  has no parent, mesh or finite-element space, to define it. It is therefore both
  a view (`evolution[i]`) and an object one builds.

This is a **surface restriction**, not a redesign: Python invents no op, renames
none, changes no semantics; it simply **does not expose** certain constructors.
Everything exposed on both sides remains a 1:1 mirror. If a new op appears, it
follows the 1:1 rule by default; hiding what builds an object by hand (a `Sub*`
constructor, `add_sub`, `add_subs`, the setters of a field zone) is the **only**
deviation allowed, and it must stay limited to that case.

### The other direction: an op that Rust *cannot* carry

`pyrucast.mesh.from_gmsh` is the model of the free functions that exist on the
Python side alone. It is not a surface choice: it reads the model of a live
**gmsh** session, so it requires a CPython interpreter carrying the `gmsh`
module. Rust cannot have it — a pure-Rust `cargo test` does not even link
libpython.

The waiver stays narrow because the function **invents no operation**: it
fetches the current model's arrays and passes them to `ops::mesh::from_arrays`,
the Rust operator, which is a strict mirror and carries all the work. `to_gmsh`,
`from_medcoupling` and `to_medcoupling` follow the same waiver for the other
ends of the exchange: each translates between a module only the interpreter has
and `ops::mesh::from_arrays` / `ops::export::to_arrays`, and imports that module
inside the function — never at `import pyrucast`. The criterion to remember for
a future case: a Python-only function is justified only if its *input* does not
exist outside the interpreter, and it must delegate its algorithm to a Rust
operator. It then goes into the `PYTHON_ONLY` of
`tests/python/test_mirror_completeness.py`, with its reason.

As in **numpy / scipy**, two forms live side by side on the Python side: the
**named** operator (`pyrucast.mesh.to_poi1(mesh)`,
`pyrucast.matrix.stiffness(model, mat)`) and, when the three conditions of "The
verb also exposed as a method" hold, the method of its subject
(`mesh.to_poi1()`, `model.stiffness_matrix(mat)`).

### The production module is reflected by a Python sub-module

Filing by produced container organises the Rust code (`src/ops/<module>/`)
**and** the Python API: a free function `ops::<module>::f` is exposed as
`pyrucast.<module>.f` (`pyrucast.mesh.to_poi1`,
`pyrucast.node_field.positions`, `pyrucast.matrix.stiffness`,
`pyrucast.solver.solve`, …). Containers (`containers::…`) and atoms
(`atoms::…`) remain top-level classes (`pyrucast.Coords`, `pyrucast.Mesh`,
`pyrucast.Node`, …). No operator of `ops` lives at the Python top level. Three
functions do, for want of a produced container: `save` and `load` (Rust module
`archive`), and `spill_stats` (Rust module `spill`).

The compiled `_pyrucast` extension, on the other hand, is **flat**: two
homonymous operators in two modules (the three `consolidate`s, `coords::set`)
carry a distinct `#[pyo3(name = "…")]` there, and the pure Python layer
re-exports them under their real name in the right sub-module. That is an
implementation detail of the private namespace, not a breach of the mirror.

The maturin *mixed layout* (`python/pyrucast/` folder, private `_pyrucast`
extension + pure Python layer) is what makes this filing possible: each module
is a real `.py` file re-exporting the symbols of the flat extension. Its
`__all__` is the **single** declaration of what it re-exports — read by the
mirror test, by `import *`, and by strict type checkers, which take any other
imported name for a private one; no `x as x` alias says it a second time.
`tests/python/test_mirror_completeness.py` checks that nothing imported from
the extension escapes it. A single `_pyrucast/__init__.pyi` stub is still
generated for the extension; since the sub-modules are only re-exports, the
types follow them without a dedicated stub.

### The wrapper files mirror the Rust tree

The `_pyrucast` extension is flat (above), but the **files** of the FFI layer
follow the same split as Rust — `containers/` (data) vs `ops/` (algorithms):

- **type wrappers** → `src/py/<type>.rs`, mirroring `src/containers/<type>`;
  only `#[pyclass]` + `#[pymethods]` live there (methods, views, dunders,
  `classmethod` constructors of the type);
- **operation wrappers** → `src/py/ops/<family>.rs`, mirroring
  `src/ops/<family>/`; the free `#[pyfunction]`s live there, with the methods
  that expose them on their subject, whether derived (`#[py_op]`, the maths macro)
  or hand-written (`merge_nodes`).

  **Exception, for `model` alone**: the wrapper of a physics of common shape is
  not written, it is **generated** by `physics_operator!` in the physics' file,
  from the same declaration as the Rust operator. `src/py/ops/model.rs` keeps
  only the shapes the macro does not cover. The reason is the cost of
  extension: a physics author writes physics, not plumbing — and a hand-written
  Python face is one more face to not forget.

This is a **navigation landmark**, not a change of surface: from a wrapper one
finds the Rust impl by path parity — `py/ops/mesh.rs` ↔ `ops/mesh/`, and `line`
↔ `ops/mesh/line.rs`. Corollary: a free function is filed by its **`ops`
family** (cf. the projection table and the explicitly settled cases below),
never by its input or output type.

## Aggregates: one or several, transparently

The containers `Mesh`, `FiniteElementSpace`, `Model`, `NodeField`,
`ElementField`, `Matrix` and `Evolution` are **aggregates**: each is a
`Vec<Handle<Sub>>` (see `aggregate.rs`). The purpose of the aggregate is to
handle **1 or several** sub-objects in one gesture, transparently. For that to
be *really* transparent in use, the user must never have to build a sub-object
and then attach it by hand, nor to "dive" into the aggregate with `parent[0]`
for the common case (a single sub-object).

Hence **a single rule**:

> **Named constructors live at the parent level and return a parent; parents are
> composed with `|` (union — Rust: `union`); the `Sub*` is an indexed view,
> never an object one builds-then-attaches.**

Three mechanical consequences:

1. **Building = a ready-to-use parent.** A named constructor that produces an
   aggregate returns the parent, not the sub-object. When it needs a support, it
   consumes the corresponding **parent** and sweeps its sub-objects: a unitary
   support → unitary aggregate, an N-zone support → N-zone aggregate. *That* is
   where the "1 or several" transparency lies. `FiniteElementSpace(mesh)` builds
   one sub-space per sub-mesh; `Mesh(coords, element_type)` creates a mesh with
   one sub-mesh; `model::heat_conduction(&fes, MaterialSymmetry::Isotropic)`
   creates one zone per sub-space.

2. **Composing = union (`|` in Python, `union` in Rust), never `add_sub` by
   hand.** To assemble heterogeneous physics / zones, one unions parents:
   Python `model.heat_conduction(fes) | model.dirichlet(...)`, Rust
   `model.union(&dirichlet)?`. The union clones the `Handle`s (refcount bump, no
   deep copy) and **deduplicates by handle**, so sub-objects are **shared**
   between parents. `|` is the only way to compose in Python: the list of zones
   of an aggregate never changes, and a loop writes `agg = agg | zone`. In Rust,
   `add_sub` (one zone) and `add_subs` (all the zones of another aggregate,
   concatenated without deduplication) remain low-level primitives, to fill an
   aggregate under construction.

3. **The `Sub*` is a view, not a construction point (Python surface).** It is
   reached by indexing (`parent[i]`), exactly as `submesh[j] → Cell` and
   `cell[k] → Node` are already views. The `Sub*` keeps its own identity
   (`Handle` sharing, reference counting), but it leaves the construction path
   **on the Python side**: the `Sub*` constructors are not exposed there, except
   that of `SubEvolution` (that is the "Accepted exception: low-level Rust,
   curated Python" above). **On the Rust side**, `SubMesh::new` & co. stay `pub`
   — the low-level layer needs them.

   **Unitary case: `.unit()`, no re-coding at the parent.** To reach a method of
   the sub-object when the aggregate is unitary, we **do not expose** the `Sub`
   method on the parent (zero re-coding): we expose `.unit()` — the **view of
   the single sub-object**, a clear error if the aggregate is not exactly
   unitary — and we write `parent.unit().method(...)`
   (`mesh.unit().add_cell(...)`, `K.unit().add_entry(...)`). It is more honest
   than `parent[0]` (which silently takes the first of several) and keeps the
   user aware that they are handling a unitary aggregate. Careful **not** to
   confuse it with the parent methods that *really aggregate* —
   sum/union/list/global (`Mesh::cell_count`, `Model::dual_vars`,
   `Matrix::n_rows`, …): those are not delegations and stay at the parent. On
   the Rust side, the low-level layer keeps its few delegations for convenience
   (`Mesh::add_cell`).

**Coercion at the boundaries.** Where an operation *really* requires a single
sub-object (e.g. the support of a `NodeField`, or `Matrix.block`), it accepts
the **parent** and unwraps its single sub-object via `Aggregate::unit` (explicit
error if the aggregate is not unitary). The user is never asked to supply the
`Sub*` itself.

What is **projected mechanically** onto Python (1:1 mirror): the parent's named
constructor (Rust `FiniteElementSpace::lagrange1` → Python `classmethod`), the
union (`union` → `__or__`), indexing → `__getitem__`. The only asymmetry is the
**non-exposure** on the Python side of what builds an object by hand (and the
unitary parent→sub coercion that accompanies it) — the exception described
above. The rule applies uniformly to the aggregates, `SubEvolution` aside, and is
carried by the `impl_aggregate!` / `impl_aggregate_pymethods!` macros.

### One zone at a time: `*_zone` and `subfespace`

An operator on aggregates (`gradient`, `deformation`, `divergence`, …) loops
over the zones and hands each one to a function that processes **a single
zone**. Three rules keep these functions recognizable:

- **Name**: the operator's name followed by `_zone` — `gradient_zone`,
  `deformation_zone`, `divergence_zone`, `dilation_zone` — never a `subspace_`
  prefix.
- **Parameter**: a `&Handle<SubFiniteElementSpace>` parameter is called
  `subfespace`, in the one-zone functions as in the `models::kernel` drivers
  they call. `sub` could be a zone of a field as well as a subspace, and
  `fespace` names the aggregate `&FiniteElementSpace`. A parameter named after
  its role (`target`, `support`) keeps that name.
- **Argument order**: the aggregate operator puts the field first, because it
  is the subject of the method (`field.gradient(fespace)`). The one-zone
  function puts the subspace first, as the drivers it calls do
  (`nodal_pointwise(subfespace, field, reads, …)`,
  `element_pointwise(subfespace, …)`, `cellwise(subfespace, …)`), and as
  `strain`, which walks the laws, each with its own subspace, and hands them all
  the same view of the field. Each layer stays consistent with its neighbours.

## A macro is justified by its number of expansions

Writing a macro costs more than writing the method it generates: it does not
read like Rust, its errors point into the expansion, and seeing the real code
requires `cargo expand`. That cost is fixed; what it buys grows with the number
of expansions. **Below a handful of expansions, we write the methods.**

The order of magnitude adopted is **four**. `impl_field_transform_pymethod!` is
expanded eleven times per family and amply pays for itself; `min`, `sum`,
`components`, `__pow__` or `__richcmp__`, generated once or twice, are
hand-written in their class's module.

**What a hand-written method shares goes into a function, not into a macro.**
The four `__richcmp__`s of the fields all call `py::field_slots::band_of`: the
semantics — which band of values a comparison states — lives in a single place,
in ordinary Rust, and is found by searching for its name.

**One macro per generated shape, and its name says the item produced.** Grouping
several shapes under the same name, each recognised by its keyword, shares
nothing: the rules of a `macro_rules!` share not one line, and the reader has to
learn a vocabulary in order to choose. Two container families are treated the
same way — `impl_field_transform_pymethod!` and
`impl_subfield_transform_pymethod!` rather than a family parameter, so that each
body names its trait and its access in plain sight.

The name follows three rules, in this order:

1. **It names what is produced, not what is passed in.** A macro binds *any*
   function of the expected shape; today's inventory is not a property of it.
   `impl_field_transform_pymethod!` and not `..._math!` — the generated method
   transforms a field into a field of the same flavour, whether the function
   passed in is `sqrt` or `normalize`. Same trap with arity: the bound function
   is unary, the produced method takes **no** argument.
2. **It names the Python species produced**, since the repository has a Rust
   side and a binding: `pymethod` for an ordinary method, `pyslot` for a slot,
   `pyfunction` for a free function. `component` alone would designate
   `Field::add_to_component` just as well, which is Rust.
3. **It carries the prefix of what it does to the declaration**: `impl_` when it
   adds methods to an already declared type, `define_` when it creates a fresh
   item (`define_polymorphic_pyfunction!` generates a function that did not
   exist).

Two to three words, as in the ecosystem (`vec!`, `bitflags!`,
`wrap_pyfunction!`): a macro name is re-read at every call, and `generate_` is
redundant with the `!` anyway.

## The direction of a macro: naming its types, or receiving them

A macro that serves several types can **name them itself** and loop over them,
or **receive them as an argument**, one call per type. The decision is not a
matter of taste: it follows the direction of the dependency.

**Downstream** — the macro lives in a module that already imports the types
served. It names them, and takes the **list** of those it serves:
`impl_field_component_pymethod! { /// … [PyNodeField, PyElementField],
add_to_component }`, the `///` doc at the head of the call. One call per family
instead of four calls, and above all the documentation written **only once** —
one type per call would have it copied as many times as there are flavours. That
is the shape of the macros in `src/py/field_macros.rs`.

**Upstream** — the macro lives in the module that defines the trait or the
machinery (`containers/field.rs`, `aggregate.rs`, `models/mod.rs`). It
**receives** its type, and each module calls it for what it implements. Having
it name `NodeField` or `PySubMesh` would invert the dependency — a container
does not know its implementers — and would take from each module the control of
what it implements.

**The exception of slots.** A slot (`__add__`, `__pow__`, `__richcmp__`,
`__len__`, `__repr__`, …) generates in pyo3 an `unsafe fn` trampoline that calls
another one. Edition 2024 no longer implicitly covers that body:
`unsafe_op_in_unsafe_fn` fires as soon as the `impl` lives outside the module
declaring the `#[pyclass]`. A slot macro therefore keeps the list shape, but is
**called from the `pyclass`'s module**, with a list of a single type. A slot
whose stub declares the CPython names by hand (`__ge__`/`__gt__`/`__le__`
/`__lt__` for `__richcmp__`) must furthermore **not** be decorated with
`gen_stub_pymethods`, otherwise it would be counted twice in the `.pyi`.

## Three display levels

Every object exposes three display levels, in layers, all wired to Python. Each
level has a distinct role and **never spills over** into the next:

| Level | Rust | Python | Role | Bound |
|---|---|---|---|---|
| summary | `Display` | `__str__` | one line: identity + key dimensions | O(1), never any content |
| structure | `Debug` | `__repr__` | counters, dimensions, names, handles, metadata (`{:#?}` indented) | bounded, never bulk content |
| content | `dump::Dump` | `dump(precision=3, max_rows=20, max_cols=12)` | full content: matrix grids, value tables, connectivity | bounded by `DumpOptions` (elision `… (N more)`) |

Rules:

- **Gradation**: each level says **at least** what the previous one says. A
  `repr` poorer than its `str`, or a `dump` that omits a metadata item of the
  `repr`, inverts the hierarchy and is fixed. It is held **by hand**, field by
  field — no test guards it, that is the price of idiomatic `Debug`s
  (`debug_struct`, `debug_map`) rather than ones built in layers.
- **Identity is that of the handle, and it is the aggregate that shows it.** A
  sub-object does not know the handle that carries it; only its holder can. An
  aggregate therefore names its zones at all three levels — `[#7f3a2c, …]` in
  the summary (elided beyond three, to stay bounded), `{<SubMesh #7f3a2c>: …}`
  in the structure, `── [0] <SubMesh #7f3a2c> ──` in the content. A sub-object
  displayed alone has no identifier, in Rust as in Python.
- **The summary and structure of a handle or of a view do not lock.** The
  `Display` of a `Handle` deliberately forbids itself from doing so — it may be
  formatted while a write guard is held, and reading would cause a deadlock —
  and the same caution holds for the views (`Cell`, `Element`): their `Display`
  and `Debug` show only the carrying handle and the index. The element type, the
  connectivity and the positions require a guard, so they live in `dump`, called
  knowingly. `{:?}` is written in error messages, sometimes while holding the
  very lock at fault. An **aggregate** does read its zones: for its structure,
  and for the summary of a `Mesh` (number of cells) or of a `Matrix`
  (dimensions). It is not formatted while a write guard is held on one of them.
- `Display`/`Debug` **never** dump bulk content (values, connectivity, grid). A
  `repr` stays bounded whatever the size of the object.
- `dump()` **prints directly to the terminal** and returns nothing (`()` in
  Rust, `None` in Python). On the Python side the printing goes through Python's
  `print` (respects `sys.stdout`, redirections, test capture). The core
  `Dump::render(&self, opts) -> String` produces the string (composition of
  aggregates); it is not exposed to Python.
- Matrices are dumped as a **labelled dense grid**: the `(node, var)` DOFs label
  rows and columns directly.
- The aggregates dump the summary then the indented `dump` of each sub-object,
  except `Matrix`, which dumps a single global grid.

On the implementation side: trait + shared helpers in `src/dump.rs` (each type
implements `render`, `dump` is provided by default); macro
`impl_aggregate_dump!` for the generic aggregates; `impl_dump_pymethod!` for the
Python wiring of the non-aggregate wrappers.

## Projection table

On the Python side, functions live in the **sub-module of the produced
container** (`pyrucast.<module>.f(...)`) — see the note on sub-modules above.

| Operation | Rust | Python |
|---|---|---|
| single-container accessor / mutation | method | method |
| derived view of a single container | method | method |
| mesh→mesh transformation | `ops::mesh::*` | `pyrucast.mesh.to_poi1`, `pyrucast.mesh.consolidate`, … |
| production of a nodal field | `ops::node_field::*` | `pyrucast.node_field.positions`, `pyrucast.node_field.restrict`, `pyrucast.node_field.merge` |
| production of an element field | `ops::element_field::*` | `pyrucast.element_field.gradient`, `pyrucast.element_field.material_field` |
| production of a finite-element space | `ops::finite_element_space::*` | `pyrucast.finite_element_space.restrict` |
| production of an evolution | `ops::evolution::*` | `pyrucast.evolution.along` |
| reduction to a number | `ops::measure::*` | `pyrucast.measure.integral` |
| scalar product of two fields, squared norm of one | `Field::dot_field`, `Field::xtx` | `pyrucast.measure.xty`, `pyrucast.measure.xtx` |
| writing into the store | `ops::coords::*` | `pyrucast.coords.set`, `pyrucast.coords.displace` |
| field → **same** field (polymorphic) | `ops::field::*` | `pyrucast.field.sqrt`, `pyrucast.field.psca` |
| writing an external format | `ops::export::*` | `pyrucast.export.export_vtk` |
| declaration of a physics | `ops::model::*` | `pyrucast.model.heat_conduction`, `pyrucast.model.dirichlet` |
| assembly `Model` → `Matrix` | `ops::matrix::*` | `pyrucast.matrix.stiffness`, `pyrucast.matrix.mass` |
| solving `A·x = b` | `ops::solver::*` | `pyrucast.solver.solve` |
| arithmetic (`+ - * /`, indexing) | operator `impl` | dunder |
| named constructor | associated fn | `classmethod` |
| verb eligible under the three conditions | free function **and** method | same — see "The verb also exposed as a method" |

`ops::geom` does not appear: its two functions (`locate_points`,
`project_points`) are the internal primitives of `model.embedded` and
`model.contact`, and are not exposed to Python. It is the only whole-module
waiver, recorded in `tests/python/test_mirror_completeness.py`.

## Explicitly settled cases

- `restrict(field, mesh)` → **`ops::node_field`** (field + mesh as peers;
  produces a nodal field).
- `merge(a, b)` → **`ops::node_field`** (two fields as peers); named alias of
  the union `a | b` (`Aggregate::union`), a non-arithmetic merge.
- field+field addition → **operator `+`** (arithmetic of values, not the
  composition of zones), not an `ops::field::add`. The `+ - * /` operators (zone
  to zone **and** aggregate to aggregate) combine **by `(support, component)`**
  in union/passthrough (a component or support on one side only = raw value
  unchanged — what lets `u + du` move `u_x` alone); the operands need neither
  the same set of components nor the same decomposition. A component is paired
  wherever each side keeps it on the support, even with several zones there. The
  result keeps both rules of a field — on one support, a component lives in one
  zone; a node several zones carry holds one value — and is checked for the
  second when a component was obtained differently from one zone to the next
  (computed here, passed through there). Primitives:
  `SubField::merge_components` (zone) / `Field::merge_field` (aggregate),
  `Field::merge_subfield` (targeted update of one zone). Where a component
  mismatch must be an error (`Evolution` interpolation),
  `SubField::check_same_components` guards `merge_components` upstream.
- matrix+matrix addition → **operator `+`** (algebraic sum of two operators),
  deliberately distinct from the composition `a | b`. `+` adds the values each
  operand was assembled with, so a matrix handed over twice counts twice
  (`k + k` = `2k`), where `|` deduplicates the blocks by handle (`k | k` = `k`).
  Reach for `|` to compose one operator out of distinct parts, for `+` to add two
  operators. The sum is assembled, and shares the blocks of both operands;
  nothing is computed again. An operand that carries a computed block and was
  never assembled is an error: its values do not exist yet. `-` negates the
  right-hand side's blocks, which copies them (the scalar factor lives in the
  block).
- `stiffness(model, mat)`, `mass(model, mat)` → **`ops::matrix`** (assembler
  family; `mass` follows `stiffness`, they do not get separated).
- `consolidate(mesh)`, `to_poi1(mesh)` → **`ops::mesh`** (single-container, but
  they produce a `Mesh` and belong to the mesher family).
- `select(field, ge=…)` → **`ops::mesh`**: it starts from a field but returns a
  `Mesh`, and one files by the output. Its twin `mask`, which rewrites the
  values without changing the structure, returns a field: it is filed in the
  module of that field, `ops::node_field` or `ops::element_field`.
- `material_field(model, …)` → **`ops::element_field`** (produces an
  `ElementField`).
- `external_forces`, `internal_forces` → **`ops::node_field`**: these are
  assemblies, but their result is a vector, not an operator. The assembly
  machinery lives at the root of `ops`, because it holds no operator:
  `ops::coloring`, called by `models::kernel` for matrices and nodal vectors
  alike, and `ops::scatter`, which only the matrices use.
- `support()` on every field → **method**, the same name for both families and
  both levels: the `Mesh` (`SubMesh`) of POI1 zones a node field (zone) lives
  on, the `FiniteElementSpace` (`SubFiniteElementSpace`) of a field at the
  Gauss points — shared, not copied. It mirrors Rust's `SubField::support()`.
- `coords()` is reserved for the **return to the container**: it returns the
  `Coords` carried. In Rust it is on `Node`, `Mesh`, `SubMesh`,
  `SubFiniteElementSpace`, `NodeField`, `SubNodeField`, `SubElementField` and
  `SubMatrix` — `SubElementField` through the `SubField` trait, `SubNodeField`
  with a method of its own that the trait implementation delegates to; in Python,
  on `Node` and `Mesh`. The *values* are therefore called **position** everywhere:
  `position()` / `set_position(…)` on `Node` as on `Coords`, and `node_field::positions(mesh)`
  for the field that reads them all. Never `coordinates`: `mesh.coords()` facing
  `mesh.coordinates()` would be two argument-less methods that nothing tells
  apart, one returning the container, the other the values.

---

# Documentation and tests

The narrative, the decision tables and the why are in the book, page
**[Documentation and tests](book/src/developper/documentation-et-tests.md)**.
Below, the rules alone.

## The four rules

1. **No page of the book owns any code, without exception.** Every ` ```rust `
   or ` ```python ` fence on a page contains a `{{#include}}` pointing at a
   source that CI runs. An example copied by hand into a page is code that
   nothing checks; it rots silently.

   **What is not code is tagged ` ```text `**: a signature annotated with `/* …
   */`, an enumeration abridged by `// … one line per physics`, a pseudo-code
   `f(...)`. This is not a waiver, it is an observation — syntax highlighting
   would lie, and the reader must see straight away that they cannot copy that
   block. The nature is judged **block by block**, never page by page.

   An often forgotten corollary: a Rust declaration copied into a page
   (`pub struct Handle<T>`, `pub trait Cancel`) **is code**. It exists in
   `src/`, it gets anchored and it gets included.

2. **Every public API item carries an executable example** in its documentation
   (`///`). That is point 3 of the *Definition of Done*. `ignore` is
   **forbidden** in a doctest: it is the marker that checks nothing. When the
   example cannot run, `no_run` (it compiles, it does not execute) or
   `compile_fail` (we document what the type system forbids). The setup lines
   are hidden with `# `, they stay compiled. `doc_lint.py doctests` refuses an
   `ignore` fence in `src/` and `macros/src/` — an ignored doctest would
   otherwise count as an example in its coverage ratchet.

3. **An example lives where it is executed**, never copied. Where, depending on
   what it illustrates:

   | the example illustrates… | it lives… | the book shows it via… |
   |---|---|---|
   | a Rust API item | a doctest on the item | nothing — it is in the rustdoc |
   | a complete Rust chain | `tests/<subject>.rs`, anchored | `{{#include ../../tests/<subject>.rs:anchor}}` |
   | a complete Python chain | `examples/<subject>.py` | `{{#include}}`, whole or anchored |
   | a teaching walkthrough | `tutoriel/<subject>.py`, anchored | `{{#include …:anchor}}` |
   | a published benchmark (Cast3M's annotated testing files) | `validation/<chapter>/<case>/run.py` | nothing — `validation/README.md` gathers it |
   | the use of an operator in Python | `tests/python/test_doc_<family>.py`, anchored | `{{#include …:anchor}}` |
   | what is **not code** | the page itself | ` ```text `, without highlighting |

   **A pure-delegation method carries no example.** It has no logic at all: it
   calls the free function, receiver included. The latter is the canonical form,
   it is the one that is documented — demanding an example of them would
   duplicate its own, and would give a second text to maintain for nothing.

   They are recognised by their **marker**: their entire documentation fits in a
   "see [`module::verb`]". It is that marker that counts, not the location —
   these blocks live in `src/ops/**/methods.rs`, but also at the bottom of
   `src/ops/matrix.rs`, and some are born of a macro on `impl $T`. The ratchet
   excludes them from the denominator on that criterion.

   **The Python surface answers to the same rule, at a looser granularity.** Its
   docstrings are written in the `///` of `src/py/`, and the module is compiled:
   one doctest per item would cost a home-made collector there, since the
   standard library's `DocTestFinder` does not descend into the functions of an
   extension module. What is required instead is that a public entry be **cited**
   by an executed example of the book — a `tests/python/test_doc_*.py`, read by
   AST so that a name in a comment or in a string does not count.

   The guarantee is narrower than that of the Rust ratchet, and that must be
   said: the granularity is the *name*, not the call, so that a `.get(` cited
   once holds for the `get`s of every container. It suffices for what is asked
   of it: **a new public entry cannot arrive without being shown**. The entries
   that no example cites yet are listed in `script/python_coverage.txt`, which can
   only shrink. A class counts as cited as soon as one of
   its methods is: idiomatic Python writes `mesh.unit()`, never `SubMesh(...)`.

   The `test_` prefix is not decorative: `pytest` only collects `test_*.py`. A
   file of example sources named otherwise is included in the book and
   **executed by nobody** — exactly what the rule seeks to prevent.

   **Anchored code lives at module level, not inside a test function.** mdbook
   does not strip the indentation of an included excerpt: anchored inside a
   function, it would show up shifted by four spaces, which no user would write.
   At module level the file also reads in the order of the page, the variables
   flowing from one anchor to the next.

   Two consequences. pytest executes the file at **collection**: an example that
   breaks is a collection error — full traceback and non-zero return code —
   hence `--continue-on-collection-errors` in `pyproject.toml`. And the
   **fixtures are not available**: an excerpt that writes files under a short
   name moves itself into a temporary folder, and **gives the current directory
   back at the end** of the module. Omitting the restitution would displace all
   the test files collected afterwards.

   Corollary: **a doctest and a book block are not the same thing.** The doctest
   serves the rustdoc reader — API reference, item by item; the book block
   serves the chapter's reader — narrative, complete chain. Two audiences, two
   sources, and we do not try to unify them.

4. **A guard is only installed once it has been deliberately broken**, at least
   once, **return code checked** — not just the display. A verification step
   that goes green without looking at anything costs more than its absence: it
   reads as coverage. `mdbook build` is one: a non-existent `{{#include}}` anchor
   returns an **empty** block with a return code of **0** and no message; a
   missing included file only produces an `ERROR` in the log, return code **0**
   as well.

## What each test proves

| kind | where | what it proves |
|---|---|---|
| unit test | `#[cfg(test)] mod tests` in `src/**.rs` | the behaviour of a unit, public or private |
| doctest | `///` and `//!` in `src/**.rs` | that the example documenting an item compiles and runs |
| integration test | `tests/*.rs` | a complete chain seen from outside the crate |
| Python test | `tests/python/*.py` | the pyo3 surface and the behaviour on the Python side |
| guard | `tests/python/test_method_exposure.py`, `test_mirror_completeness.py` | an **API invariant**, not a behaviour |
| example | `examples/*.py` | an end-to-end user chain |
| tutorial script | `tutoriel/*.py` | a complete teaching walkthrough |
| validation case | `validation/*/*/run.py`, run by `tests/python/test_validation.py` | a published benchmark met within its tolerance, compared with the reference and with Cast3M 2026 |
| bench | `benches/*.rs` | a **performance**, never a correctness |

A bench never replaces a test: it measures, it asserts nothing. It does not run
in CI.

## Choice of inclusion mechanism

`{{#include}}` if cargo (or pytest, or `run_examples`) already compiles the
file — the verification happens at the source, mdbook only displays it.
`{{#rustdoc_include}}` is only of interest for a file that *nothing else*
compiles: it passes the whole file to rustdoc while displaying only the anchor.
There is none in this repository today, and there is no reason to create one.

## Equations in the book

mdBook runs Markdown before MathJax, so the TeX of a page is written **with
Markdown escapes**:

- delimiters `\\[ … \\]` and `\\( … \\)` — a single `\[` becomes `[`, and the
  equation is plain text;
- a TeX command made of a backslash and a punctuation sign doubles its
  backslash: `\\,` `\\;` `\\!` `\\{` `\\}` `\\|`; a row break is `\\\\`;
- `\_` for an underscore after a punctuation sign (`}\_{`), which would
  otherwise open emphasis; `\'` for a prime, which smart punctuation would
  otherwise turn into a curly quote;
- no line of an equation starts with `=`, `+`, `-`, `:`, `#` or `>`: Markdown
  reads it as a heading, a list item or a definition — the operator ends the
  previous line instead;
- no backtick in an equation (`\texttt{…}`), and no `|` in an equation inside a
  table (`\lvert … \rvert`).

`doc_lint.py equations` compares each equation of the source, Markdown escapes
applied, with the TeX MathJax finds in the built page, and flags on the source
alone the escapes Markdown eats without a trace and the lines it reads as a
block.

## Docstrings of the Python API

The docstring of a public function is the **only** place its contract is
written: the book's operator reference is generated from it
(`script/book_pyapi.py`), and `help()` and the editor show it as it is. The
book keeps, in French, what is not contract: how the function works inside,
the theory, the figures.

A docstring is written in the `///` of its binding (`src/py/ops/*.rs`, the
`python:` literal of a `physics_operator!` call) or in the Python function
itself (`_gmsh.py`, `_med.py`), in English, in Markdown:

- **The first line** is one sentence of at most 80 characters, ending with a
  period, alone in its paragraph: it is the row of the summary table.
- Then the description, then these sections, each optional, in this order:
  `# Parameters`, `# Returns`, `# Raises`, `# Notes`, `# See also`. The types
  are not repeated: the signature gives them.
- **Every parameter is cited** between backticks at least once, usually as a
  bullet of `# Parameters`.
- `# Raises` names the exception type Python sees and the cases, checked by
  running them: `PyrucastError::Message` becomes `RuntimeError`, an unknown
  option string `ValueError`, a wrong argument type `TypeError`.
- Formulas in Unicode between backticks — no TeX, no figure: a docstring is
  read in a terminal.
- No French book page cited by its title.
  A public function is cited by its full name, `pyrucast.mesh.skin`, which the
  reference turns into a link.

Two names tie a function to the book:

- **its example**: an anchor `module-function` (`# ANCHOR: mesh-skin`) in any
  `tests/python/test_doc_*.py`, one per function, with English comments. An
  example that belongs to no page lives in `tests/python/test_doc_reference.py`.
- **its algorithm page**: the page declares it, with `{{#pyalgo mesh.skin}}`
  under the heading of the section that tells how it works. The docstring
  carries no link to the book.

`doc_lint.py docstrings` checks the writing rule; `doc_lint.py reference` that
every function is rendered once, listed once in the summary by theme, and that
every `module-function` anchor and every `pyalgo` name designate a function
that exists.

## No comparison with another code

Code, comments, docstrings, tests, examples, `book/` and `.md` files describe
pyrucast by itself: they neither compare it with another finite-element code nor
name the equivalent operator of one. The exceptions:

- the `validation/` folder, whose purpose is to compare, the test that runs its
  cases (`tests/python/test_validation.py`), and the lines that say what this
  folder holds;
- the two correspondence tables, `opérateur_castem.csv` and
  `modèle_castem.csv`.

Saying where pyrucast comes from ("inspired by cast3m") is not a comparison.
Neither is documenting a tool pyrucast exchanges data with (gmsh, medcoupling).

## A waiver carries a reason

Every exclusion from a guard lives in a **name → reason dictionary**, accompanied
by a hygiene test that fails if the entry becomes stale. That is the pattern
already in place in `tests/python/test_method_exposure.py` and
`test_mirror_completeness.py`; no other is created.

What remains to be done is not a waiver, and carries no reason: the items without
an example and the docstrings that break the writing rule are listed in the
ratchet files `script/doc_coverage.txt`, `script/python_coverage.txt` and
`script/docstring_debt.txt`. `doc_lint.py` fails on an item missing from them, and
on an entry that is no longer needed.

---

# Shared objects and locks

An object is held through a `Handle`, and several objects can hold the same one.
Two questions follow: may it still be modified, and how is it locked? The eight
rules below answer them. This part is the reference: the other files point to it,
and `CLAUDE.md` recalls the main ones in one line.

**The protection is best effort.** Follow these rules and everything works.
Depart from them and nothing is guaranteed: the program may freeze, or return a
wrong result without a word. The code refuses some mistakes and lets others
through. The main protections are:

- a mesh zone on which a finite-element space, a node field or a matrix is built,
  or which is the master of a contact, is **sealed**: its cells no longer change.
  So is a block of an assembled matrix;
- Python has no method that writes a field (rule 1);
- `read()` and `write()` keep a reader from seeing an object half written.

The rules are not enforced further, on purpose: a justified exception stays
possible, with a comment that gives its reason.

## Dependency or shortcut

An object holds another one for one of two reasons.

**A dependency**: the object means nothing without the other one. The link
cannot be broken.

| Object | depends on |
|---|---|
| node field | its POI1 support |
| finite-element space | its mesh zones |
| element field | its finite-element space |
| model | its finite-element spaces, or the mesh zones it links |
| matrix | its supports, the model, the material and the state it is computed from |
| evolution | the fields it interpolates |

**A shortcut**: a result kept to avoid computing it twice. The link can be
broken at any time.

| Object | keeps a shortcut to |
|---|---|
| mesh zone | its POI1 companion, its node → row table |
| finite-element space | the groups of cells that can be written in parallel |
| model | the sparsity of its matrices |
| matrix | its factorization |

A node field built on a mesh depends on the POI1 companion, not on the mesh. An
aggregate (`Mesh`, `NodeField`, …) is a list of zones: it shows them as they are.

## Consistency

1. **An object on which another one depends is not modified.** Create a new one.
   As long as nothing depends on it, an object is modified freely.

   A field goes further: it does not change once it is created, and every
   operation returns a new one. A numpy array can therefore read a zone in place
   (buffer protocol) for as long as it lives. In Rust, the setters of a zone
   (`&mut self`) fill it while the code that builds the field is still the only
   one to hold it: before the zone goes behind a `Handle`, or through `write()`
   just after.

2. **An object that changes detaches from its shortcuts.** They are built again
   on demand. The former shortcut is left intact: other objects may depend on it.

   `merge_nodes(in_place=True)` is the reference example. A zone in which a node
   is replaced detaches from its POI1 companion; a node field built before keeps
   that companion. `restrict` reads it on the new one, node by node: a node the
   field did not hold gets `0.0`, so the field must cover the nodes that the weld
   keeps.

3. **An operator returns a new object.** One that modifies its argument says so
   with `in_place=True`. The operators of `coords` move the nodes: see rule 4.

4. **Two exceptions.** The colour of a zone (`face_color`) only serves the plots:
   it changes at any time. The `Coords` changes all the time: adding nodes
   disturbs nobody, but once nodes have moved, or the active configuration has
   changed, compute again what depends on the geometry.

## Locks

5. **One operator runs at a time.** The parallelism is inside the operator, with
   `rayon`. Python guarantees it, since pyrucast keeps the GIL for the whole
   call; in Rust, it is up to the caller.

6. **An operator takes its guards when it starts and keeps them until its work is
   done.** It locks each `Handle<T>` it is given; the functions below work on a
   plain `&T`, in place and without a copy, and see neither a lock nor a
   `Handle`.

   The locks then follow one another in a natural order, with nothing to
   remember: each object leads to the next, from a field to its finite-element
   space, its mesh zone, then the `Coords`.

   This is the ideal case, to follow as far as possible. The usual exceptions:

   - the `Coords` in a mesh operator, which is released before the nodes are
     written (rule 8);
   - an operator that builds an object on a mesh zone (node field, matrix block,
     finite-element space): it builds the object first, then takes its guard on
     the zone, because the constructor seals the zone (rule 7);
   - an operator that goes through the zones one after the other, which holds
     each of them for its turn only;
   - the drivers of `models::kernel`, which receive the fields already locked but
     lock the geometry themselves;
   - a function that needs the object itself and not only its content, to keep it
     in its result or to recognise it: it receives the `Handle<T>`.

   The kernel of a physics is no exception: it sees neither a lock nor a `Handle`.

   `ReadGuards` takes several zones at once, a zone listed twice being locked
   once. It is a convenience: plain `read()` calls are just as correct.

7. **Never write an object while holding a guard on it**: the program freezes,
   even with a single thread. Two writes are easy to miss:

   - the `Coords` counts the uses of each node: creating, cloning or destroying a
     `Node`, creating or destroying a mesh zone, changing its cells (`add_cell`,
     `remap_nodes`), all write it;
   - building an object on a mesh zone seals the zone, which writes it. On a zone
     already sealed nothing is written, so the mistake may only show up with a
     new mesh.

8. **The `Coords` is locked as briefly as possible, and written in one batch**
   (`add_nodes`, `set_positions`). A mesh operator reads the positions, releases
   the guard, computes, then writes all its nodes at once. A computation loop
   keeps the read guard for the loop, and no longer.
