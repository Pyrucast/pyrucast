"""Python tests for the Matrix / SubMatrix containers."""

import math

import pyrucast
import pytest


def _poi1(c, ids):
    """Build a unit POI1 Mesh in `c` over the given node ids (used as a
    block support — Matrix.block accepts a unitary Mesh)."""
    mesh = pyrucast.Mesh(c, "POI1")
    for nid in ids:
        mesh.unit().add_cell([nid])
    return mesh


def _make_block(c, row_ids, col_ids, dual_vars, primal_vars, symmetry="none"):
    """A single COO block, returned as the `SubMatrix` view of a unit
    `Matrix` (SubMatrix is no longer constructed directly — see
    CONVENTIONS.md). The view supports `add_entry` / `get` / `n_rows`."""
    return pyrucast.Matrix.block(
        _poi1(c, row_ids),
        _poi1(c, col_ids),
        dual_vars,
        primal_vars,
        ordering="nodes_then_vars",
        symmetry=symmetry,
    )[0]


# ─── SubMatrix — construction ───────────────────────────────────────────────


def test_empty_sub_matrix():
    c = pyrucast.Coords(1)
    a = c.add_node([0.0])
    b = c.add_node([1.0])
    m = _make_block(c, [a, b], [a, b], ["q"], ["T"])
    assert m.n_rows == 2
    assert m.n_cols == 2
    assert m.entry_count == 0
    assert m.is_symmetric is False


def test_sub_matrix_symmetric_flag():
    c = pyrucast.Coords(1)
    a = c.add_node([0.0])
    m = _make_block(c, [a], [a], ["q"], ["T"], symmetry="full")
    assert m.is_symmetric is True


def test_sub_matrix_factor_defaults_to_one():
    c = pyrucast.Coords(1)
    a = c.add_node([0.0])
    m = _make_block(c, [a], [a], ["q"], ["T"])
    assert m.factor == 1.0


# ─── SubMatrix — add_entry / get ────────────────────────────────────────────


def test_sub_matrix_add_entry_and_get():
    c = pyrucast.Coords(1)
    a = c.add_node([0.0])
    b = c.add_node([1.0])
    m = _make_block(c, [a, b], [a, b], ["q"], ["T"], symmetry="full")
    m.add_entry(a, "q", a, "T", 2.0)
    m.add_entry(a, "q", b, "T", -1.0)
    m.add_entry(b, "q", a, "T", -1.0)
    m.add_entry(b, "q", b, "T", 2.0)
    assert m.n_rows == 2
    assert m.n_cols == 2
    assert m.entry_count == 4
    assert m.get(a, "q", a, "T") == 2.0
    assert m.get(a, "q", b, "T") == -1.0
    assert m.get(b, "q", a, "T") == -1.0
    assert m.get(b, "q", b, "T") == 2.0


def test_memory_bytes_counts_what_is_stored():
    c = pyrucast.Coords(1)
    a = c.add_node([0.0])
    b = c.add_node([1.0])
    m = _make_block(c, [a, b], [a, b], ["q"], ["T"], symmetry="full")
    empty = m.memory_bytes
    m.add_entry(a, "q", b, "T", -1.0)
    # One entry more: a row index, a column index and a value.
    assert m.memory_bytes == empty + 24


def test_sub_matrix_get_unknown_returns_zero():
    c = pyrucast.Coords(1)
    a = c.add_node([0.0])
    m = _make_block(c, [a], [a], ["q"], ["T"])
    assert m.get(a, "x", a, "y") == 0.0


def test_sub_matrix_repeated_entries_sum():
    c = pyrucast.Coords(1)
    a = c.add_node([0.0])
    m = _make_block(c, [a], [a], ["q"], ["T"])
    m.add_entry(a, "q", a, "T", 2.0)
    m.add_entry(a, "q", a, "T", 1.5)
    m.add_entry(a, "q", a, "T", -0.5)
    assert m.get(a, "q", a, "T") == 3.0
    assert m.entry_count == 3


def test_block_refuses_a_support_that_repeats_a_node():
    """A block numbers its rows one per node and takes its supports as they
    are: a support listing a node twice is refused at once. A node field on
    that zone lands on its POI1 companion instead, one row per distinct node."""
    c = pyrucast.Coords(1)
    a = c.add_node([0.0])
    b = c.add_node([1.0])
    repeated = pyrucast.mesh.poi1_from_nodes([a, a, b])
    with pytest.raises(RuntimeError, match="distinct node"):
        pyrucast.Matrix.block(repeated, repeated, ["q"], ["T"])
    field = pyrucast.NodeField(repeated, ["T"])
    assert field.node_count == 2


def test_an_assembled_matrix_seals_its_blocks():
    """The values of an assembled matrix were computed from its blocks'
    entries: a block takes no more once the matrix is assembled."""
    c = pyrucast.Coords(1)
    a = c.add_node([0.0])
    k = pyrucast.Matrix.block(_poi1(c, [a]), _poi1(c, [a]), ["q"], ["T"])
    k[0].add_entry(a, "q", a, "T", 2.0)
    k.assemble()
    with pytest.raises(RuntimeError, match="assembled matrix"):
        k[0].add_entry(a, "q", a, "T", 2.0)
    assert k.get(a, "q", a, "T") == 2.0


def test_sub_matrix_row_and_col_dofs():
    c = pyrucast.Coords(1)
    a = c.add_node([0.0])
    b = c.add_node([1.0])
    m = _make_block(c, [a, b], [a, b], ["q"], ["T"])
    m.add_entry(a, "q", a, "T", 1.0)
    m.add_entry(b, "q", b, "T", 2.0)
    assert m.row_dofs() == [(a.id, "q"), (b.id, "q")]
    assert m.col_dofs() == [(a.id, "T"), (b.id, "T")]
    assert m.field_names() == ["q", "T"]


def test_sub_matrix_entries_preserves_insertion_order():
    c = pyrucast.Coords(1)
    a = c.add_node([0.0])
    b = c.add_node([1.0])
    m = _make_block(c, [a, b], [a, b], ["a"], ["b"])
    m.add_entry(a, "a", a, "b", 1.0)
    m.add_entry(b, "a", b, "b", 2.0)
    m.add_entry(a, "a", a, "b", 3.0)
    entries = m.entries()
    assert len(entries) == 3
    assert entries[0] == (a.id, "a", a.id, "b", 1.0)
    assert entries[1] == (b.id, "a", b.id, "b", 2.0)
    assert entries[2] == (a.id, "a", a.id, "b", 3.0)
    assert len(m) == 3


def test_sub_matrix_repr_and_str():
    c = pyrucast.Coords(1)
    a = c.add_node([0.0])
    m = _make_block(c, [a], [a], ["q"], ["T"], symmetry="full")
    m.add_entry(a, "q", a, "T", 2.0)
    assert "SubMatrix" in repr(m)
    # The debug form names the declared share, so a wrong variant shows.
    assert "symmetry: Full" in repr(m)
    s = str(m)
    assert "SubMatrix" in s
    assert "1 row" in s
    assert "symmetric" in s


# ─── Matrix aggregate ───────────────────────────────────────────────────────


def test_empty_matrix_aggregate():
    m = pyrucast.Matrix()
    assert m.n_rows == 0
    assert m.n_cols == 0
    assert m.entry_count == 0
    assert m.symmetric is True  # vacuously
    assert len(m) == 0


def test_matrix_aggregates_two_blocks():
    c = pyrucast.Coords(1)
    a = c.add_node([0.0])
    b = c.add_node([1.0])
    # Block A: row a, cols (a, b) — rectangular, so it carries no symmetry.
    block_a = _make_block(c, [a], [a, b], ["q"], ["T"], symmetry="none")
    block_a.add_entry(a, "q", a, "T", 2.0)
    block_a.add_entry(a, "q", b, "T", -1.0)
    # Block B: row b, cols (a, b) — rectangular too.
    block_b = _make_block(c, [b], [a, b], ["q"], ["T"], symmetry="none")
    block_b.add_entry(b, "q", a, "T", -1.0)
    block_b.add_entry(b, "q", b, "T", 2.0)

    k = pyrucast.Matrix()
    k.add_sub(block_a)
    k.add_sub(block_b)
    k.assemble()

    assert len(k) == 2
    assert len(k) == 2
    assert k.n_rows == 2
    assert k.n_cols == 2
    # The assembled array IS symmetric, and the flag still says False: cut into
    # row slices, neither block can declare it. A rectangular block is never
    # `full`, and these two are not each other's transpose either, so no `half`
    # pair expresses it. A symmetry is forgotten, never invented.
    assert [k.get(r, "q", c, "T") for r in (a, b) for c in (a, b)] == [2, -1, -1, 2]
    assert k.symmetric is False


def test_matrix_compose_blocks_with_union():
    """`Matrix.block(...) + Matrix.block(...)` composes blocks the
    parent-level way; entries are filled through the block view `[0]`."""
    c = pyrucast.Coords(1)
    a = c.add_node([0.0])
    b = c.add_node([1.0])
    ba = pyrucast.Matrix.block(
        _poi1(c, [a]), _poi1(c, [a, b]), ["q"], ["T"], symmetry="none"
    )
    ba[0].add_entry(a, "q", a, "T", 2.0)
    ba[0].add_entry(a, "q", b, "T", -1.0)
    bb = pyrucast.Matrix.block(
        _poi1(c, [b]), _poi1(c, [a, b]), ["q"], ["T"], symmetry="none"
    )
    bb[0].add_entry(b, "q", a, "T", -1.0)
    bb[0].add_entry(b, "q", b, "T", 2.0)

    k = ba | bb
    k.assemble()
    assert len(k) == 2
    assert k.n_rows == 2
    assert k.n_cols == 2
    # Row slices again: symmetric as an array, undeclarable block by block.
    assert [k.get(r, "q", c, "T") for r in (a, b) for c in (a, b)] == [2, -1, -1, 2]
    assert k.symmetric is False


def test_matrix_get_sums_across_blocks():
    c = pyrucast.Coords(1)
    a = c.add_node([0.0])
    block_a = _make_block(c, [a], [a], ["q"], ["T"])
    block_a.add_entry(a, "q", a, "T", 2.0)
    block_b = _make_block(c, [a], [a], ["q"], ["T"])
    block_b.add_entry(a, "q", a, "T", 0.5)
    k = pyrucast.Matrix()
    k.add_sub(block_a)
    k.add_sub(block_b)
    assert k.get(a, "q", a, "T") == 2.5


def test_matrix_symmetric_is_and_of_blocks():
    c = pyrucast.Coords(1)
    a = c.add_node([0.0])
    block_a = _make_block(c, [a], [a], ["q"], ["T"], symmetry="full")
    block_b = _make_block(c, [a], [a], ["q"], ["T"], symmetry="none")
    k = pyrucast.Matrix()
    k.add_sub(block_a)
    k.add_sub(block_b)
    assert k.symmetric is False


def test_matrix_entries_concatenates_blocks():
    c = pyrucast.Coords(1)
    a = c.add_node([0.0])
    b = c.add_node([1.0])
    block_a = _make_block(c, [a], [a], ["q"], ["T"])
    block_a.add_entry(a, "q", a, "T", 1.0)
    block_b = _make_block(c, [b], [b], ["q"], ["T"])
    block_b.add_entry(b, "q", b, "T", 2.0)
    k = pyrucast.Matrix()
    k.add_sub(block_a)
    k.add_sub(block_b)
    entries = k.entries()
    assert len(entries) == 2
    assert entries[0] == (a.id, "q", a.id, "T", 1.0)
    assert entries[1] == (b.id, "q", b.id, "T", 2.0)


def test_entries_reads_what_get_reads():
    """A computed block holds no value: its `entries` raises, as its `get`
    does. An assembled matrix lists its assembled values, row by row."""
    c = pyrucast.Coords(1)
    a = c.add_node([0.0])
    b = c.add_node([1.0])
    fes = pyrucast.FiniteElementSpace(pyrucast.mesh.line(a, b, 1))
    model = pyrucast.model.heat_conduction(fes)
    materials = pyrucast.element_field.material_field(model, [("k", 1.0)])
    k = pyrucast.matrix.stiffness(model, materials)
    with pytest.raises(RuntimeError, match="computed block holds no value"):
        k[0].get(a, "q", a, "T")
    with pytest.raises(RuntimeError, match="computed block holds no value"):
        k[0].entries()
    assert k.entries() == [
        (a.id, "q", a.id, "T", 1.0),
        (a.id, "q", b.id, "T", -1.0),
        (b.id, "q", a.id, "T", -1.0),
        (b.id, "q", b.id, "T", 1.0),
    ]


# ─── Matrix — norm ──────────────────────────────────────────────────────────


def test_norm_reads_the_largest_coefficient():
    """Without a filter, the norm is the largest |v| read on `entries()` —
    a negative coefficient may dominate."""
    c = pyrucast.Coords(1)
    a = c.add_node([0.0])
    b = c.add_node([1.0])
    block = _make_block(c, [a, b], [a, b], ["q"], ["T"], symmetry="full")
    block.add_entry(a, "q", a, "T", 2.0)
    block.add_entry(a, "q", b, "T", -1.0)
    block.add_entry(b, "q", a, "T", -1.0)
    block.add_entry(b, "q", b, "T", -5.0)
    k = pyrucast.Matrix()
    k.add_sub(block)
    k.assemble()
    assert k.norm() == max(abs(v) for *_, v in k.entries())
    assert k.norm() == 5.0
    # The same, with the filters that keep every row and column.
    assert k.norm(0, ["q"], ["T"]) == 5.0


def test_norm_does_not_hide_an_undefined_coefficient():
    """A NaN on a row f_x: the norm is NaN, and so is that of the rows f_x;
    the rows f_y, which do not carry it, are still measured."""
    c = pyrucast.Coords(dim=1)
    a, b = c.add_node([0.0]), c.add_node([1.0])
    block = _make_block(c, [a, b], [a, b], ["f_x", "f_y"], ["u_x", "u_y"])
    block.add_entry(a, "f_x", a, "u_x", 2.0)
    block.add_entry(b, "f_x", b, "u_x", math.nan)
    block.add_entry(b, "f_y", b, "u_y", 3.0)
    k = pyrucast.Matrix()
    k.add_sub(block)
    k.assemble()
    assert math.isnan(k.norm())
    assert math.isnan(k.norm(0, ["f_x"]))
    assert k.norm(0, ["f_y"]) == 3.0


def test_norm_filters_rows_and_columns():
    """`dual_vars` selects the rows, `primal_vars` the columns; a name the
    matrix does not carry is ignored, and an empty list keeps nothing."""
    c = pyrucast.Coords(dim=1)
    o = c.add_node([0.0])
    l = c.add_node([1.0])
    barre = pyrucast.mesh.line(o, l, 2)
    fes = pyrucast.FiniteElementSpace(barre)
    conduction = pyrucast.model.heat_conduction(fes)
    appui = pyrucast.model.dirichlet(
        pyrucast.mesh.poi1_from_nodes([o]), conduction, "T"
    )
    modele = conduction | appui
    materiaux = pyrucast.element_field.material_field(modele, [("k", 1.0)])
    k = pyrucast.matrix.stiffness(modele, materiaux)
    assert k.norm() == 4.0
    assert k.norm(0, ["imposed"]) == 1.0  # the constraint's row
    assert k.norm(0, None, ["lambda"]) == 1.0  # the multiplier's column
    assert k.norm(0, ["q", "absent"]) == 4.0  # the absent name is ignored
    assert k.norm(0, ["lambda"]) == 0.0  # no row carries it: nothing kept
    assert k.norm(0, []) == 0.0


def test_norm_reads_what_assembly_summed():
    """Two contributions to the same coefficient are summed in the assembled
    values: the norm reads the sum, not what was written."""
    c = pyrucast.Coords(1)
    a = c.add_node([0.0])
    block = _make_block(c, [a], [a], ["q"], ["T"], symmetry="full")
    block.add_entry(a, "q", a, "T", 2.0)
    block.add_entry(a, "q", a, "T", -3.0)
    k = pyrucast.Matrix()
    k.add_sub(block)
    k.assemble()
    assert k.norm() == 1.0


def test_norm_of_an_empty_matrix_is_zero():
    assert pyrucast.Matrix.empty().norm() == 0.0


def test_norm_refuses_any_other_order():
    c = pyrucast.Coords(1)
    a = c.add_node([0.0])
    block = _make_block(c, [a], [a], ["q"], ["T"], symmetry="full")
    block.add_entry(a, "q", a, "T", 2.0)
    k = pyrucast.Matrix()
    k.add_sub(block)
    k.assemble()
    with pytest.raises(RuntimeError, match="only the norm 0 is implemented"):
        k.norm(2)


def test_norm_refuses_an_unassembled_matrix():
    c = pyrucast.Coords(1)
    a = c.add_node([0.0])
    b = c.add_node([1.0])
    fes = pyrucast.FiniteElementSpace(pyrucast.mesh.line(a, b, 1))
    model = pyrucast.model.heat_conduction(fes)
    materials = pyrucast.element_field.material_field(model, [("k", 1.0)])
    k = pyrucast.matrix.stiffness(model, materials)
    without_values = k.filter("thermal")
    with pytest.raises(RuntimeError, match="no assembled values"):
        without_values.norm()


def test_matrix_mul_field_returns_matrix_vector_product():
    """`matrix * NodeField` (unchanged despite `__mul__` now also accepting a
    `float` — the two are dispatched by `extract`)."""
    c = pyrucast.Coords(1)
    a = c.add_node([0.0])
    b = c.add_node([1.0])
    block = _make_block(c, [a, b], [a, b], ["q"], ["T"], symmetry="full")
    block.add_entry(a, "q", a, "T", 2.0)
    block.add_entry(a, "q", b, "T", -1.0)
    block.add_entry(b, "q", a, "T", -1.0)
    block.add_entry(b, "q", b, "T", 2.0)
    k = pyrucast.Matrix()
    k.add_sub(block)
    k.assemble()

    x_mesh = pyrucast.Mesh(c, "POI1")
    x_mesh.unit().add_cell([a])
    x_mesh.unit().add_cell([b])
    x = pyrucast.NodeField(x_mesh, ["T"])
    x[0].set_value(a, "T", 1.0)
    x[0].set_value(b, "T", 1.0)

    y = k * x
    assert y.value(a, "q") == 1.0
    assert y.value(b, "q") == 1.0


def test_an_empty_matrix_adds_and_multiplies_as_zero():
    """`Matrix.empty()` is zero: it adds nothing to a matrix, and its product
    with a field is an empty field."""
    c = pyrucast.Coords(1)
    a = c.add_node([0.0])
    block = _make_block(c, [a], [a], ["q"], ["T"], symmetry="full")
    block.add_entry(a, "q", a, "T", 2.0)
    k = pyrucast.Matrix.empty()
    k.add_sub(block)
    k.assemble()
    x_mesh = pyrucast.Mesh(c, "POI1")
    x_mesh.unit().add_cell([a])
    x = pyrucast.NodeField(x_mesh, [("T", 1.0)])

    assert len(pyrucast.Matrix.empty() * x) == 0
    assert ((k + pyrucast.Matrix.empty()) * x).value(a, "q") == 2.0


def test_matrix_mul_and_truediv_scale_by_factor():
    c = pyrucast.Coords(1)
    a = c.add_node([0.0])
    b = c.add_node([1.0])
    block = _make_block(c, [a, b], [a, b], ["q"], ["T"], symmetry="full")
    block.add_entry(a, "q", a, "T", 2.0)
    block.add_entry(b, "q", b, "T", 4.0)
    k = pyrucast.Matrix()
    k.add_sub(block)

    scaled = k * 2.5
    assert scaled[0].factor == 2.5
    assert k[0].factor == 1.0, "k must be untouched by scaling"
    scaled.assemble()
    assert scaled.get(a, "q", a, "T") == 5.0
    assert scaled.get(b, "q", b, "T") == 10.0

    halved = scaled / 2.0
    assert halved[0].factor == 1.25
    assert scaled[0].factor == 2.5, "/ must not mutate its source either"
    halved.assemble()
    assert halved.get(a, "q", a, "T") == 2.5
    assert halved.get(b, "q", b, "T") == 5.0


def test_scalar_reads_on_either_side_and_negates():
    """`s * k` mirrors `k * s`, and `-k` is `k * -1.0` — all lazy."""
    c = pyrucast.Coords(1)
    a = c.add_node([0.0])
    block = _make_block(c, [a], [a], ["q"], ["T"], symmetry="full")
    block.add_entry(a, "q", a, "T", 2.0)
    k = pyrucast.Matrix()
    k.add_sub(block)

    left = 3.0 * k
    left.assemble()
    assert left.get(a, "q", a, "T") == 6.0

    negated = -k
    negated.assemble()
    assert negated.get(a, "q", a, "T") == -2.0
    assert k[0].factor == 1.0, "k must be untouched"
    assert (-block).factor == -1.0


def test_division_by_zero_is_refused():
    """A divisor no matrix survives is refused at the operator, rather than
    seeding an `inf` that surfaces as a `NaN` inside the solver."""
    c = pyrucast.Coords(1)
    a = c.add_node([0.0])
    block = _make_block(c, [a], [a], ["q"], ["T"], symmetry="full")
    block.add_entry(a, "q", a, "T", 2.0)
    k = pyrucast.Matrix()
    k.add_sub(block)

    with pytest.raises(ZeroDivisionError):
        k / 0.0
    with pytest.raises(ValueError):
        k / float("inf")
    with pytest.raises(ZeroDivisionError):
        block / 0.0
    with pytest.raises(ValueError):
        block / float("inf")


def test_sub_matrix_scales_like_the_matrix():
    """A block carries the same scalar algebra as the aggregate: `*`, `/`,
    the scalar on either side, and the unary minus — all on `factor`, so no
    stored value is rewritten."""
    c = pyrucast.Coords(1)
    a = c.add_node([0.0])
    block = _make_block(c, [a], [a], ["q"], ["T"], symmetry="full")
    block.add_entry(a, "q", a, "T", 2.0)

    assert (block * 2.5).factor == 2.5
    assert (2.5 * block).factor == 2.5
    assert (block / 4.0).factor == 0.25
    assert (-block).factor == -1.0
    assert block.factor == 1.0, "the source block is untouched"

    # The factor reaches the values the block emits, and chains.
    scaled = block * 3.0
    assert scaled.get(a, "q", a, "T") == 6.0
    assert (scaled / 2.0).get(a, "q", a, "T") == 3.0

    # And a scaled block still sums like any other.
    total = scaled + block
    total.assemble()
    assert total.get(a, "q", a, "T") == 8.0


def test_sum_counts_a_shared_block_twice_where_union_drops_it():
    """What parts `+` from `|`: a sum counts a contribution once per handing
    over, a union drops a block whose slot it already holds."""
    c = pyrucast.Coords(1)
    a = c.add_node([0.0])
    block = _make_block(c, [a], [a], ["q"], ["T"], symmetry="full")
    block.add_entry(a, "q", a, "T", 2.0)
    k = pyrucast.Matrix()
    k.add_sub(block)

    total = k + k
    assert len(total) == 2
    total.assemble()
    assert total.get(a, "q", a, "T") == 4.0, "k + k is 2k"

    union = k | k
    assert len(union) == 1
    union.assemble()
    assert union.get(a, "q", a, "T") == 2.0, "k | k is k"

    diff = k - k
    diff.assemble()
    assert diff.get(a, "q", a, "T") == 0.0
    assert k[0].factor == 1.0, "the operands are untouched"


def test_a_block_and_a_matrix_mix_in_a_sum():
    """Both operands may be a `Matrix` or a `SubMatrix`, either way round."""
    c = pyrucast.Coords(1)
    a = c.add_node([0.0])
    block = _make_block(c, [a], [a], ["q"], ["T"], symmetry="full")
    block.add_entry(a, "q", a, "T", 2.0)
    k = pyrucast.Matrix()
    k.add_sub(block)

    for total in (k + block, block + k, block + block):
        assert len(total) == 2
        total.assemble()
        assert total.get(a, "q", a, "T") == 4.0

    with pytest.raises(TypeError):
        k + "not a matrix"


def _bar_with_a_stretched_configuration():
    """A bar of two SEG2 of length 1/2, conductivity 1, with a second
    configuration where every length doubles; and its middle node."""
    c = pyrucast.Coords(1)
    nodes = [c.add_node([x]) for x in (0.0, 0.5, 1.0)]
    mesh = pyrucast.Mesh(c, "SEG2")
    mesh.unit().add_cell([nodes[0], nodes[1]])
    mesh.unit().add_cell([nodes[1], nodes[2]])
    model = pyrucast.model.heat_conduction(pyrucast.FiniteElementSpace(mesh))
    materials = pyrucast.element_field.material_field(
        model, [("k", 1.0), ("rho", 1.0), ("cp", 1.0)]
    )
    stretch = pyrucast.NodeField(mesh, ["u_x"])
    for n, x in zip(nodes, (0.0, 0.5, 1.0), strict=True):
        stretch[0].set_value(n, "u_x", x)
    stretched = c.add_config("stretched")
    pyrucast.coords.displace_from(stretch, c.active, stretched, ["u_x"])
    return model, materials, c, stretched, nodes[1]


def test_a_sum_adds_each_operand_as_it_was_assembled():
    """A matrix holds the values of the configuration it was assembled on; a
    sum adds them as they are, whatever configuration is active, and a
    second `assemble` changes nothing."""
    model, materials, coords, stretched, middle = _bar_with_a_stretched_configuration()
    on_rest = pyrucast.matrix.stiffness(model, materials)
    with coords.in_config(stretched):
        on_stretched = pyrucast.matrix.stiffness(model, materials)
    # Two conductances 1/ℓ meet at the middle node: 4 at rest, 2 stretched.
    assert on_rest.get(middle, "q", middle, "T") == pytest.approx(4.0, abs=1e-12)
    assert on_stretched.get(middle, "q", middle, "T") == pytest.approx(2.0, abs=1e-12)

    total = on_rest + on_stretched
    assert total.get(middle, "q", middle, "T") == pytest.approx(6.0, abs=1e-12)
    with coords.in_config(stretched):
        total.assemble()
    assert total.get(middle, "q", middle, "T") == pytest.approx(6.0, abs=1e-12)


def test_a_lumped_mass_survives_a_sum():
    """A lumped mass holds values and no block: a sum keeps them."""
    model, materials, _, _, middle = _bar_with_a_stretched_configuration()
    k = pyrucast.matrix.stiffness(model, materials)
    lumped = pyrucast.matrix.mass(model, materials).lump()
    total = k + lumped
    expected = k.get(middle, "q", middle, "T") + lumped.get(middle, "q", middle, "T")
    assert lumped.get(middle, "q", middle, "T") > 0.0
    assert total.get(middle, "q", middle, "T") == pytest.approx(expected, abs=1e-12)


def test_values_never_assembled_raise_rather_than_read_zero():
    """Blocks put together without their values — `filter` here — have none
    to add or read until assembled."""
    model, materials, _, _, middle = _bar_with_a_stretched_configuration()
    k = pyrucast.matrix.stiffness(model, materials)
    thermal = k.filter("thermal")
    with pytest.raises(RuntimeError, match="never assembled"):
        thermal + k
    with pytest.raises(RuntimeError, match="computed block"):
        thermal.get(middle, "q", middle, "T")
    with pytest.raises(RuntimeError, match="computed block"):
        k[0].get(middle, "q", middle, "T")
    thermal.assemble()
    total = thermal + k
    assert total.get(middle, "q", middle, "T") == pytest.approx(8.0, abs=1e-12)


def test_scaling_an_assembled_matrix_needs_no_reassembly():
    """Scaling carries the assembled CSR along, scaled: the result is usable
    without a second assembly — which would re-run every element kernel."""
    c = pyrucast.Coords(1)
    a = c.add_node([0.0])
    b = c.add_node([1.0])
    mesh = pyrucast.Mesh(c, "SEG2")
    mesh.unit().add_cell([a, b])
    fes = pyrucast.FiniteElementSpace(mesh)
    model = pyrucast.model.heat_conduction(fes)
    materials = pyrucast.element_field.material_field(model, [("k", 1.0)])
    k = pyrucast.matrix.stiffness(model, materials)

    scaled = k * 3.0
    # No `assemble()` here: a computed block whose CSR had been dropped would
    # read back as zero.
    assert abs(scaled.get(a, "q", a, "T") - 3.0 * k.get(a, "q", a, "T")) < 1e-12
    assert k[0].factor == 1.0, "the source is untouched"


def test_assemble_reassembles_scaled_mass_union_stiffness():
    """`M/dt + K` via `(mass / dt) | stiffness` then `sys.assemble()`
    — the dynamics idiom documented in book/src/matrix.md. `K` carries the
    Dirichlet multiplier DOF that `M` doesn't (a constraint only ever enters
    the stiffness matrix); the union/reassembly must still work and leave
    that DOF's entries untouched by `M`."""
    c = pyrucast.Coords(1)
    a = c.add_node([0.0])
    b = c.add_node([1.0])
    mesh = pyrucast.Mesh(c, "SEG2")
    mesh.unit().add_cell([a, b])
    fes = pyrucast.FiniteElementSpace(mesh)

    imposed = pyrucast.mesh.poi1_from_nodes([a])
    mult_mesh = pyrucast.mesh.barycenter(imposed)
    mult = mult_mesh.node(0, 0, 0)
    conduction = pyrucast.model.heat_conduction(fes)
    dirichlet = pyrucast.model.dirichlet(imposed, conduction, "T")
    model = pyrucast.model.heat_conduction(fes) | dirichlet
    materials = pyrucast.element_field.material_field(
        model, [("k", 1.0), ("rho", 2.0), ("cp", 3.0)]
    )

    k = pyrucast.matrix.stiffness(model, materials)
    m = pyrucast.matrix.mass(model, materials)

    dt = 0.5
    m_dt = m / dt
    sys = m_dt | k
    sys.assemble()

    tol = 1e-12
    # K_e = k/h·[[1,-1],[-1,1]] = [[1,-1],[-1,1]] (h=1); C_e = ρcp·h/6·[[2,1],[1,2]]
    # = [[2,1],[1,2]] (ρ=2, cp=3); M/dt = C/0.5 = [[4,2],[2,4]].
    assert abs(sys.get(a, "q", a, "T") - (1.0 + 4.0)) < tol
    assert abs(sys.get(a, "q", b, "T") - (-1.0 + 2.0)) < tol
    assert abs(sys.get(b, "q", a, "T") - (-1.0 + 2.0)) < tol
    assert abs(sys.get(b, "q", b, "T") - (1.0 + 4.0)) < tol
    # The multiplier row/col is K's alone — M never carries it.
    assert sys.get(mult, "T", a, "T") == k.get(mult, "T", a, "T")
    assert sys.get(a, "q", mult, "T") == k.get(a, "q", mult, "T")


def test_matrix_repr_and_str():
    c = pyrucast.Coords(1)
    a = c.add_node([0.0])
    block_a = _make_block(c, [a], [a], ["q"], ["T"], symmetry="full")
    block_a.add_entry(a, "q", a, "T", 2.0)
    k = pyrucast.Matrix()
    k.add_sub(block_a)
    assert "Matrix" in repr(k)
    s = str(k)
    assert "Matrix" in s
    assert "1 row" in s
    assert "symmetric" in s


# ─── dump() — third display level ───────────────────────────────────────────


def test_sub_matrix_dump_prints_labeled_grid(capsys):
    c = pyrucast.Coords(1)
    a = c.add_node([0.0])
    b = c.add_node([1.0])
    block = _make_block(c, [a, b], [a, b], ["q"], ["T"])
    block.add_entry(a, "q", a, "T", 2.0)
    block.add_entry(a, "q", b, "T", -1.0)
    block.add_entry(b, "q", b, "T", 2.0)

    # dump() prints to stdout and returns nothing.
    assert block.dump() is None
    s = capsys.readouterr().out
    assert s.splitlines()[0].startswith("SubMatrix")
    # In-line DOF labels on both axes + values at default precision (3).
    assert f"({a.id},q)" in s
    assert f"({a.id},T)" in s
    assert "2.000" in s and "-1.000" in s

    # precision is honoured.
    block.dump(precision=1)
    assert "2.0" in capsys.readouterr().out


def test_matrix_dump_prints_global_grid_and_elides(capsys):
    c = pyrucast.Coords(1)
    a = c.add_node([0.0])
    b = c.add_node([1.0])
    # Both rectangular, so neither carries any symmetry.
    block_a = _make_block(c, [a], [a, b], ["q"], ["T"], symmetry="none")
    block_a.add_entry(a, "q", a, "T", 2.0)
    block_b = _make_block(c, [b], [a, b], ["q"], ["T"], symmetry="none")
    block_b.add_entry(b, "q", b, "T", 2.0)
    k = pyrucast.Matrix()
    k.add_sub(block_a)
    k.add_sub(block_b)

    # Global labelled grid, built without assemble(), printed to stdout.
    k.dump()
    s = capsys.readouterr().out
    assert s.splitlines()[0].startswith("Matrix")
    assert f"({a.id},T)" in s
    # max_rows elides the grid and notes the overflow.
    k.dump(max_rows=1)
    assert "de plus" in capsys.readouterr().out


def test_model_stiffness_matrix_is_the_conductivity_of_a_unit_quad():
    # Bilinear QUA4 on the unit square: K = k/6·[[4, −1, −2, −1], …], the
    # closed form of ∫ ∇Nᵢ·k∇Nⱼ — independent of the assembler.
    c = pyrucast.Coords(2)
    n = [c.add_node(p) for p in ([0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0])]
    mesh = pyrucast.Mesh(c, "QUA4")
    mesh.unit().add_cell(n)
    model = pyrucast.model.heat_conduction(pyrucast.FiniteElementSpace(mesh))
    k = 3.0
    materials = pyrucast.element_field.material_field(model, [("k", k)])

    kmat = model.stiffness_matrix(materials)
    for j, coef in enumerate([4.0, -1.0, -2.0, -1.0]):
        assert kmat.get(n[0], "q", n[j], "T") == pytest.approx(k * coef / 6.0)


def test_a_lumped_mass_describes_itself_like_any_matrix(tmp_path):
    """`lump` returns a matrix with diagonal blocks on the row supports of the
    mass: it solves, multiplies, filters and survives a save like the mass."""
    c = pyrucast.Coords(1)
    a = c.add_node([0.0])
    b = c.add_node([1.0])
    bar = pyrucast.mesh.line(a, b, 2)
    model = pyrucast.model.heat_conduction(pyrucast.FiniteElementSpace(bar))
    materials = pyrucast.element_field.material_field(
        model, [("k", 1.0), ("rho", 1.0), ("cp", 1.0)]
    )
    lumped = pyrucast.matrix.mass(model, materials).lump()
    assert len(lumped) == 1
    assert lumped.physics() == ["thermal"]
    assert lumped.symmetric
    # Row sums of a unit capacity on two SEG2 of length 1/2: 1/4, 1/2, 1/4.
    assert [v for *_, v in lumped.entries()] == pytest.approx([0.25, 0.5, 0.25])

    rhs = pyrucast.NodeField(bar, ["q"])
    rhs.unit().set_uniform("q", 1.0)
    t = lumped.solve(rhs)
    assert t.value(a, "T") == pytest.approx(4.0)
    assert (lumped * t).value(a, "q") == pytest.approx(1.0)
    assert len(lumped.filter("thermal")) == 1

    path = str(tmp_path / "lumped.pyr")
    pyrucast.save(path, {"m": lumped})
    reloaded = pyrucast.load(path)["m"]
    reloaded.assemble()
    assert [v for *_, v in reloaded.entries()] == pytest.approx([0.25, 0.5, 0.25])
