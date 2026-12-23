"""Python tests for NodeField (aggregate) and SubNodeField (zone view)."""

import gc as pygc
import math

import pyrucast
import pytest


def _poi1_with(n_nodes, dim=2):
    c = pyrucast.Coords(dim)
    coords = [0.0] * dim
    nodes = [c.add_node([float(i)] + coords[1:]) for i in range(n_nodes)]
    mesh = pyrucast.Mesh(c, "POI1")
    for n in nodes:
        mesh.unit().add_cell([n])
    return c, nodes, mesh


def _two_zone_mesh():
    """Two TRI3 zones sharing an interface edge (nodes n1, n2)."""
    c = pyrucast.Coords(2)
    n0 = c.add_node([0.0, 0.0])
    n1 = c.add_node([1.0, 0.0])
    n2 = c.add_node([0.0, 1.0])
    n3 = c.add_node([1.0, 1.0])
    za = pyrucast.Mesh(c, "TRI3")
    za.unit().add_cell([n0, n1, n2])
    zb = pyrucast.Mesh(c, "TRI3")
    zb.unit().add_cell([n1, n3, n2])
    return c, [n0, n1, n2, n3], za | zb


# ─── Construction ────────────────────────────────────────────────────────────


def test_a_component_given_a_value_holds_it_at_every_node():
    """A `(name, value)` entry starts at `value`, a bare name at zero."""
    _, nodes, mesh = _two_zone_mesh()
    f = pyrucast.NodeField(mesh, [("T", 20.0), "u_x"])
    assert f.components() == ["T", "u_x"]
    assert f.values(nodes, "T") == [20.0] * 4
    assert f.values(nodes, "u_x") == [0.0] * 4
    # Every zone holds it: the two zones agree at the nodes they share.
    f.check()
    g = pyrucast.NodeField(mesh[0], [("T", -1.5)])
    assert g.min("T") == g.max("T") == -1.5
    with pytest.raises(TypeError):
        pyrucast.NodeField(mesh, [("T", "hot")])


def test_an_empty_field_takes_zones_with_the_union():
    _, nodes, mesh = _two_zone_mesh()
    empty = pyrucast.NodeField.empty()
    assert len(empty) == 0
    assert empty.components() == []
    filled = empty | pyrucast.NodeField(mesh, [("T", 2.0)])
    assert len(filled) == 2
    assert filled.values(nodes, "T") == [2.0] * 4


def test_from_mesh_zero_initialized():
    _c, _nodes, sm = _poi1_with(3)
    f = pyrucast.NodeField(sm, ["T"])
    assert len(f) == 1
    assert f.node_count == 3
    assert f.components() == ["T"]
    sub = f.unit()
    assert sub.component_count == 1
    for i in range(3):
        assert sub.get(i, 0) == 0.0


def test_non_poi1_support_uses_distinct_nodes():
    # A non-POI1 mesh is accepted: each zone's sub-field is supported on
    # the distinct nodes of its submesh.
    c = pyrucast.Coords(2)
    a = c.add_node([0.0, 0.0])
    b = c.add_node([1.0, 0.0])
    seg = pyrucast.Mesh(c, "SEG2")
    seg.unit().add_cell([a, b])
    f = pyrucast.NodeField(seg, ["T"])
    assert f.node_count == 2
    assert f.value(a, "T") == 0.0


def test_rejects_empty_components():
    _c, _nodes, sm = _poi1_with(1)
    try:
        pyrucast.NodeField(sm, [])
    except RuntimeError:
        pass
    else:
        raise AssertionError("expected RuntimeError for empty components")


def test_rejects_duplicate_components():
    _c, _nodes, sm = _poi1_with(1)
    try:
        pyrucast.NodeField(sm, ["UX", "UX"])
    except RuntimeError:
        pass
    else:
        raise AssertionError("expected RuntimeError for duplicate components")


def test_one_sub_per_submesh():
    _c, _nodes, mesh = _two_zone_mesh()
    f = pyrucast.NodeField(mesh, ["T"])
    assert len(f) == 2
    # 4 distinct nodes; the interface nodes are stored once per zone.
    assert f.node_count == 4
    assert f[0].node_count == 3
    assert f[1].node_count == 3


def test_components_per_submesh():
    _c, nodes, mesh = _two_zone_mesh()
    f = pyrucast.NodeField.with_components_per_submesh(mesh, [["T"], ["UX", "UY"]])
    assert f.components() == ["T", "UX", "UY"]
    # T lives on zone 0 only: defined at n0, absent at n3.
    assert f.value(nodes[0], "T") == 0.0
    try:
        f.value(nodes[3], "T")
    except RuntimeError:
        pass
    else:
        raise AssertionError("expected RuntimeError for (n3, T)")


def test_values_fill_a_zone_and_read_back_through_numpy():
    np = pytest.importorskip("numpy")
    _c, _nodes, mesh = _two_zone_mesh()
    z = pyrucast.NodeField(mesh, [("UX", 1.0), ("UY", -2.0)])[1]
    z.set(0, 1, 5.0)
    again = pyrucast.NodeField(z.support(), z.components(), values=np.asarray(z))
    assert len(again) == 1
    assert np.asarray(again[0]).tolist() == np.asarray(z).tolist()
    # Zones add up on one support only: the copy stands on `z.support()`.
    assert np.asarray(again[0] + z).tolist() == (2 * np.asarray(z)).tolist()


def test_values_of_one_component_may_be_a_flat_list():
    _c, nodes, sm = _poi1_with(3)
    t = pyrucast.NodeField(sm, ["T"], values=[1.0, 2.0, 3.0])
    assert t.values(nodes, "T") == [1.0, 2.0, 3.0]


def test_values_refusals():
    np = pytest.importorskip("numpy")
    _c, _nodes, mesh = _two_zone_mesh()
    zone = mesh[0]  # 3 nodes
    with pytest.raises(ValueError, match=r"shape \(2, 3\)"):
        pyrucast.NodeField(zone, ["A", "B"], values=np.zeros((2, 3)))
    with pytest.raises(ValueError, match=r"shape \(5,\)"):
        pyrucast.NodeField(zone, ["A"], values=np.zeros(5))
    with pytest.raises(ValueError, match="2 submeshes"):
        pyrucast.NodeField(mesh, ["A"], values=np.zeros(3))
    with pytest.raises(TypeError, match="names its columns"):
        pyrucast.NodeField(zone, [("A", 1.0)], values=np.zeros(3))
    with pytest.raises(TypeError, match="ascontiguousarray"):
        pyrucast.NodeField(zone, ["A", "B"], values=np.zeros((2, 3)).T)
    with pytest.raises(TypeError, match="ascontiguousarray"):
        pyrucast.NodeField(zone, ["A"], values=np.zeros(3, dtype=np.float32))


# ─── Zone view (SubNodeField) ────────────────────────────────────────────────


def test_get_set_multi_component():
    _c, _nodes, sm = _poi1_with(2)
    f = pyrucast.NodeField(sm, ["UX", "UY", "UZ"])
    sub = f.unit()
    sub.set(0, 0, 1.0)
    sub.set(0, 1, 2.0)
    sub.set(0, 2, 3.0)
    sub.set(1, 1, -7.0)
    assert sub.node_values(0) == [1.0, 2.0, 3.0]
    assert sub.node_values(1) == [0.0, -7.0, 0.0]


def test_by_node_id_access():
    _c, nodes, sm = _poi1_with(2)
    f = pyrucast.NodeField(sm, ["T", "P"])
    sub = f.unit()
    ci_p = sub.component_index("P")
    assert ci_p == 1
    sub.set_by_node(nodes[1], ci_p, 42.0)
    assert sub.get_by_node(nodes[1], ci_p) == 42.0


def test_unknown_node_or_component():
    c, _nodes, sm = _poi1_with(1)
    f = pyrucast.NodeField(sm, ["T"])
    sub = f.unit()
    assert sub.component_index("missing") is None
    other = c.add_node(
        [99.0, 99.0]
    )  # alive in the config but not in the field's support
    try:
        sub.get_by_node(other, 0)
    except RuntimeError:
        pass
    else:
        raise AssertionError("expected RuntimeError for unknown NodeId")


def test_subfield_getitem_setitem():
    _c, nodes, sm = _poi1_with(2)
    f = pyrucast.NodeField(sm, ["UX", "UY"])
    f[0][nodes[0], "UX"] = 7.0
    f[0][nodes[1], "UY"] = -3.0
    assert f[0][nodes[0], "UX"] == 7.0
    assert f[0][nodes[1], "UY"] == -3.0
    assert f[0][nodes[0], "UY"] == 0.0


# ─── Lending the values (buffer protocol) ────────────────────────────────────


def test_a_zone_lends_its_values_as_a_read_only_block():
    """`memoryview` needs no numpy: one row per node, one column per component."""
    _c, _nodes, sm = _poi1_with(3)
    z = pyrucast.NodeField(sm, [("UX", 1.0), ("UY", 2.0)])[0]
    z.set(1, 0, -4.0)
    m = memoryview(z)
    assert (m.ndim, m.shape, m.format, m.readonly) == (2, (3, 2), "d", True)
    assert m.tolist() == [[z.get(i, c) for c in range(2)] for i in range(3)]


def test_numpy_reads_a_zone_in_place_rows_in_the_order_of_its_support():
    np = pytest.importorskip("numpy")
    _c, _nodes, mesh = _two_zone_mesh()
    z = pyrucast.NodeField(mesh, ["T", "Q"])[1]
    support = z.support()
    rows = [support[i].nodes()[0] for i in range(len(support))]
    for i, node in enumerate(rows):
        z.set_value(node, "T", 10.0 * i)
        z.set_value(node, "Q", -float(i))
    a = np.asarray(z)
    assert a.tolist() == [[z.value(n, c) for c in z.components()] for n in rows]
    assert np.shares_memory(a, np.asarray(z))
    with pytest.raises(ValueError):
        a[0, 0] = 1.0


_ZONE_WRITES = {
    "set": lambda z, n: z.set(0, 0, 1.0),
    "set_by_node": lambda z, n: z.set_by_node(n, 0, 1.0),
    "set_value": lambda z, n: z.set_value(n, "T", 1.0),
    "set_uniform": lambda z, n: z.set_uniform("T", 1.0),
    "setitem": lambda z, n: z.__setitem__((n, "T"), 1.0),
    "add_to_component": lambda z, n: z.add_to_component("T", 1.0),
    "sub_to_component": lambda z, n: z.sub_to_component("T", 1.0),
    "mul_to_component": lambda z, n: z.mul_to_component("T", 3.0),
    "div_to_component": lambda z, n: z.div_to_component("T", 4.0),
}


@pytest.mark.parametrize("write", _ZONE_WRITES.values(), ids=_ZONE_WRITES.keys())
def test_a_zone_refuses_every_write_while_a_view_reads_it(write):
    _c, nodes, sm = _poi1_with(2)
    z = pyrucast.NodeField(sm, [("T", 2.0)])[0]
    view = memoryview(z)
    with pytest.raises(BufferError, match="1 buffer view"):
        write(z, nodes[0])
    assert view.tolist() == [[2.0], [2.0]]
    view.release()
    write(z, nodes[0])
    assert z.get(0, 0) != 2.0


def test_the_loan_follows_the_zone_and_a_refused_write_changes_no_zone():
    """`f[1]` is a new wrapper each time, on the same zone: the view on one is
    seen from the field, which then writes none of its zones."""
    _c, _nodes, mesh = _two_zone_mesh()
    f = pyrucast.NodeField(mesh, [("T", 1.0)])
    view = memoryview(f[1])
    with pytest.raises(BufferError):
        f.add_to_component("T", 1.0)
    assert f[0].max("T") == 1.0
    view.release()
    f.add_to_component("T", 1.0)
    assert f[0].max("T") == f[1].max("T") == 2.0


# ─── Aggregate reads, coherence ──────────────────────────────────────────────


def test_value_first_zone_wins_and_check():
    _c, nodes, mesh = _two_zone_mesh()
    f = pyrucast.NodeField(mesh, ["T"])
    interface = nodes[1]
    # Diverging values at the interface: reads pick zone 0, check() raises.
    f[0].set_value(interface, "T", 1.0)
    f[1].set_value(interface, "T", 2.0)
    assert f.value(interface, "T") == 1.0
    try:
        f.check()
    except RuntimeError:
        pass
    else:
        raise AssertionError("expected RuntimeError from check() on conflict")
    # Re-aligned values: check() passes.
    f[1].set_value(interface, "T", 1.0)
    f.check()


def test_field_counts_its_nodes_once_its_support_is_dropped():
    c = pyrucast.Coords(1)
    a = c.add_node([0.0])
    nid = a.id
    sm = pyrucast.Mesh(c, "POI1")
    sm.unit().add_cell([a])
    field = pyrucast.NodeField(sm, ["T"])

    # The sub-field shares the SubMesh handle, so per-node refcounts are
    # only Node + SubMesh = 2 (the field adds no per-node incref).
    assert c.refcount(nid) == 2

    del a
    del sm
    pygc.collect()
    # The field still holds a clone of the SubMesh handle, so the
    # SubMesh stays alive and keeps counting the node (refcount = 1).
    assert c.refcount(nid) == 1

    del field
    pygc.collect()
    assert c.refcount(nid) == 0
    assert c.node_count == 1  # the node itself stays


def test_values_batch_list_submesh_and_mesh():
    c, nodes, sm = _poi1_with(4)
    f = pyrucast.NodeField(sm, ["T"])
    for i, n in enumerate(nodes):
        f[0].set_value(n, "T", float(i * 10))  # 0, 10, 20, 30

    # 1) A plain list of nodes → values in the same order (duplicates kept).
    assert f.values([nodes[2], nodes[0], nodes[2]], "T") == [20.0, 0.0, 20.0]

    # 2) A POI1 Mesh → its points in connectivity order.
    probe = pyrucast.Mesh(c, "POI1")
    for n in (nodes[3], nodes[1]):
        probe.unit().add_cell([n])
    assert f.values(probe, "T") == [30.0, 10.0]

    # 3) A POI1 SubMesh (the single zone of that mesh).
    assert f.values(probe.unit(), "T") == [30.0, 10.0]


def test_values_batch_errors_on_absent_and_bad_arg():
    _c, nodes, mesh = _two_zone_mesh()
    f = pyrucast.NodeField.with_components_per_submesh(mesh, [["T"], ["UX", "UY"]])
    # T lives on zone 0 only: absent at n3 → raises, like value().
    try:
        f.values([nodes[3]], "T")
    except RuntimeError:
        pass
    else:
        raise AssertionError("expected RuntimeError for (n3, T)")
    # A wrong argument type is rejected.
    try:
        f.values("nope", "T")
    except TypeError:
        pass
    else:
        raise AssertionError("expected TypeError for str argument")


# ─── coordinates / set_positions / displace ────────────────────────────────


def test_positions_poi1_mesh_xyz():
    c = pyrucast.Coords(3)
    a = c.add_node([1.0, 2.0, 3.0])
    b = c.add_node([4.0, 5.0, 6.0])
    mesh = pyrucast.Mesh(c, "POI1")
    mesh.unit().add_cell([a])
    mesh.unit().add_cell([b])

    f = pyrucast.node_field.positions(mesh)
    assert f.components() == ["X", "Y", "Z"]
    assert f.node_count == 2
    assert f.value(a, "X") == 1.0
    assert f.value(a, "Y") == 2.0
    assert f.value(a, "Z") == 3.0
    assert f.value(b, "Z") == 6.0


def test_positions_converts_non_poi1_and_deduplicates():
    c = pyrucast.Coords(2)
    a = c.add_node([0.0, 0.0])
    b = c.add_node([1.0, 0.0])
    cc = c.add_node([0.5, 1.0])
    d = c.add_node([1.5, 1.0])

    tri = pyrucast.Mesh(c, "TRI3")
    tri.unit().add_cell([a, b, cc])
    tri.unit().add_cell([b, d, cc])

    f = pyrucast.node_field.positions(tri)
    assert f.components() == ["X", "Y"]  # 2-D ⇒ X, Y only
    assert f.node_count == 4  # shared nodes appear once
    assert f.value(cc, "X") == 0.5
    assert f.value(d, "X") == 1.5


def test_positions_component_subset():
    c = pyrucast.Coords(3)
    a = c.add_node([1.0, 2.0, 3.0])
    mesh = pyrucast.Mesh(c, "POI1")
    mesh.unit().add_cell([a])

    f = pyrucast.node_field.positions(mesh, ["X", "Z"])
    assert f.components() == ["X", "Z"]
    assert f.value(a, "X") == 1.0
    assert f.value(a, "Z") == 3.0


def test_positions_rejects_axis_beyond_dimension():
    c = pyrucast.Coords(2)
    a = c.add_node([0.0, 0.0])
    mesh = pyrucast.Mesh(c, "POI1")
    mesh.unit().add_cell([a])
    try:
        pyrucast.node_field.positions(mesh, ["Z"])  # no Z in 2-D
    except RuntimeError:
        pass
    else:
        raise AssertionError("expected RuntimeError for Z on a 2-D mesh")


def test_set_positions_writes_positions():
    c = pyrucast.Coords(2)
    a = c.add_node([0.0, 0.0])
    b = c.add_node([1.0, 1.0])
    mesh = pyrucast.Mesh(c, "POI1")
    mesh.unit().add_cell([a])
    mesh.unit().add_cell([b])

    # Read current positions into a field, move node a, write it all back.
    f = pyrucast.node_field.positions(mesh)  # components X, Y
    f[0][a, "X"] = 10.0
    f[0][a, "Y"] = 20.0
    pyrucast.coords.set(f)  # default components ["X", "Y"]
    assert a.position() == [10.0, 20.0]
    assert b.position() == [1.0, 1.0]


def test_displace_adds_displacement():
    c = pyrucast.Coords(2)
    a = c.add_node([0.0, 0.0])
    b = c.add_node([1.0, 1.0])
    mesh = pyrucast.Mesh(c, "POI1")
    mesh.unit().add_cell([a])
    mesh.unit().add_cell([b])

    d = pyrucast.NodeField(mesh, ["u_x", "u_y"])
    d[0][a, "u_x"] = 5.0
    d[0][a, "u_y"] = -1.0
    d[0][b, "u_x"] = 2.0
    pyrucast.coords.displace(d)  # default components ["u_x", "u_y"]
    assert a.position() == [5.0, -1.0]
    assert b.position() == [3.0, 1.0]


def test_repr_str_node_field():
    _c, _nodes, sm = _poi1_with(3)
    f = pyrucast.NodeField(sm, ["UX", "UY"])
    assert "NodeField" in repr(f)
    assert "1 subfield(s)" in str(f)
    s = str(f.unit())
    assert "3 node(s)" in s
    assert "2 component(s)" in s
    assert "UX, UY" in s


# ─── Operators ───────────────────────────────────────────────────────────────


def test_subfield_add_scalar():
    _c, nodes, sm = _poi1_with(2)
    f = pyrucast.NodeField(sm, ["T"])
    f[0].set_value(nodes[0], "T", 1.0)
    f[0].set_value(nodes[1], "T", 2.0)
    g = f[0] + 10.0
    assert g.value(nodes[0], "T") == 11.0
    assert g.value(nodes[1], "T") == 12.0
    # The original is untouched.
    assert f.value(nodes[0], "T") == 1.0


def test_subfield_pow_scalar():
    _c, nodes, sm = _poi1_with(2)
    f = pyrucast.NodeField(sm, ["T"])
    f[0].set_value(nodes[0], "T", 2.0)
    f[0].set_value(nodes[1], "T", 3.0)
    g = f[0] ** 2.0
    assert g.value(nodes[0], "T") == 4.0
    assert g.value(nodes[1], "T") == 9.0
    # Fractional exponent: square root.
    h = f[0] ** 0.5
    assert abs(h.value(nodes[1], "T") - 3.0**0.5) < 1e-12
    # Original untouched.
    assert f.value(nodes[0], "T") == 2.0


def test_field_pow_scalar_aggregate():
    _c, nodes, sm = _poi1_with(2)
    f = pyrucast.NodeField(sm, ["T"])
    f[0].set_value(nodes[0], "T", 3.0)
    g = f**3.0
    assert g.value(nodes[0], "T") == 27.0


def test_subfield_pow_field_elementwise():
    # field ** field is strict and element-by-element.
    _c, nodes, sm = _poi1_with(2)
    base = pyrucast.NodeField(sm, ["T"])
    expo = pyrucast.NodeField(sm, ["T"])
    base[0].set_value(nodes[0], "T", 2.0)
    base[0].set_value(nodes[1], "T", 5.0)
    expo[0].set_value(nodes[0], "T", 3.0)
    expo[0].set_value(nodes[1], "T", 2.0)
    g = base[0] ** expo[0]
    assert g.value(nodes[0], "T") == 8.0
    assert g.value(nodes[1], "T") == 25.0


def test_pow_rejects_modulo():
    _c, nodes, sm = _poi1_with(1)
    f = pyrucast.NodeField(sm, ["T"])
    f[0].set_value(nodes[0], "T", 2.0)
    # Ternary pow(base, exp, mod) is meaningless on float fields.
    try:
        pow(f[0], 2.0, 3.0)
    except TypeError:
        pass
    else:
        raise AssertionError("expected TypeError for pow with modulo")


# ─── element-wise unary maths (numpy-style top-level functions) ───────────────


def test_unary_math_on_aggregate_and_subfield():
    _c, nodes, sm = _poi1_with(3)
    f = pyrucast.NodeField(sm, ["T"])
    f[0].set_value(nodes[0], "T", 0.0)
    f[0].set_value(nodes[1], "T", math.pi)
    f[0].set_value(nodes[2], "T", 4.0)

    cosf = pyrucast.field.cos(f)  # aggregate → aggregate
    assert abs(cosf.value(nodes[0], "T") - 1.0) < 1e-12
    assert abs(cosf.value(nodes[1], "T") + 1.0) < 1e-12
    # Original is untouched.
    assert f.value(nodes[1], "T") == math.pi

    assert abs(pyrucast.field.sqrt(f).value(nodes[2], "T") - 2.0) < 1e-12
    assert abs(pyrucast.field.exp(f).value(nodes[0], "T") - 1.0) < 1e-12

    # Works on a single zone (SubNodeField) too.
    g = pyrucast.field.sin(f[0])
    assert abs(g.value(nodes[1], "T") - math.sin(math.pi)) < 1e-12


@pytest.mark.parametrize(
    "function, reference",
    [
        (pyrucast.field.sinh, math.sinh),
        (pyrucast.field.cosh, math.cosh),
        (pyrucast.field.tanh, math.tanh),
        (pyrucast.field.tan, math.tan),
        (pyrucast.field.log10, math.log10),
    ],
)
def test_unary_math_matches_the_standard_library(function, reference):
    # Each value goes through the field function and through `math`, value by
    # value: the standard library is the independent reference.
    values = [0.25, 0.5, 1.5]
    _c, nodes, sm = _poi1_with(len(values))
    f = pyrucast.NodeField(sm, ["T"])
    for node, v in zip(nodes, values):
        f[0].set_value(node, "T", v)

    image = function(f)
    for node, v in zip(nodes, values):
        assert image.value(node, "T") == pytest.approx(reference(v))


def test_unary_math_log_unguarded_is_nan():
    _c, nodes, sm = _poi1_with(1)
    f = pyrucast.NodeField(sm, ["T"])
    f[0].set_value(nodes[0], "T", -1.0)
    assert math.isnan(pyrucast.field.log(f).value(nodes[0], "T"))


def test_unary_math_rejects_bad_operand():
    try:
        pyrucast.field.cos("nope")
    except TypeError:
        pass
    else:
        raise AssertionError("expected TypeError for non-field operand")


def test_union_is_structural_merge():
    # `a | b` unites zones (shared handles) — it does NOT add values. The two
    # zones live on distinct support SubMeshes, so they stay separate.
    _c, nodes, mesh = _two_zone_mesh()
    a = pyrucast.NodeField(mesh[0], ["T"])
    b = pyrucast.NodeField(mesh[1], ["P"])
    a[0].set_value(nodes[0], "T", 1.0)
    f = a | b
    assert len(f) == 2
    assert f.components() == ["T", "P"]
    assert f.value(nodes[0], "T") == 1.0
    assert f.value(nodes[3], "P") == 0.0


def test_union_aggregate_plus_subfield():
    _c, _nodes, mesh = _two_zone_mesh()
    a = pyrucast.NodeField(mesh[0], ["T"])
    b = pyrucast.NodeField(mesh[1], ["T"])
    f = a | b[0]
    assert len(f) == 2


def test_union_subfield_plus_aggregate_still_fuses_same_support():
    # Reflected form `sub | agg` (NodeField.__ror__): the sub-zone comes first,
    # and `finalize()` still fuses zones sharing a support — same result as
    # `agg | sub`, only the zone order differs.
    _c, nodes, mesh = _two_zone_mesh()
    a = pyrucast.NodeField(mesh[0], ["T"])
    a[0].set_value(nodes[0], "T", 1.0)
    b = pyrucast.NodeField(mesh, ["P"])
    f = a[0] | b
    assert len(f) == 2
    assert f.components() == ["T", "P"]
    assert f.value(nodes[0], "T") == 1.0
    f.check()


def test_union_field_to_itself_dedups_by_handle():
    # Same handle on both sides: the union deduplicates by handle, so a single
    # zone remains (and the object is never re-locked).
    _c, _nodes, sm = _poi1_with(1)
    a = pyrucast.NodeField(sm, ["T"])
    f = a | a
    assert len(f) == 1
    f.check()  # coherent


def test_union_rejects_bad_operand():
    _c, _nodes, sm = _poi1_with(1)
    f = pyrucast.NodeField(sm, ["T"])
    try:
        f | "nope"
    except TypeError:
        pass
    else:
        raise AssertionError("expected TypeError for str operand")


# ─── merge / restrict ────────────────────────────────────────────────────────


def test_merge_compatible_and_conflict():
    # a on {n0, n1}, b on {n1, n2} — n1 shared. Union = {n0, n1, n2}.
    c = pyrucast.Coords(1)
    n0 = c.add_node([0.0])
    n1 = c.add_node([1.0])
    n2 = c.add_node([2.0])
    sm_a = pyrucast.Mesh(c, "POI1")
    sm_a.unit().add_cell([n0])
    sm_a.unit().add_cell([n1])
    sm_b = pyrucast.Mesh(c, "POI1")
    sm_b.unit().add_cell([n1])
    sm_b.unit().add_cell([n2])
    a = pyrucast.NodeField(sm_a, ["T"])
    b = pyrucast.NodeField(sm_b, ["T"])
    a[0].set_value(n0, "T", 5.0)
    a[0].set_value(n1, "T", 3.0)
    b[0].set_value(n1, "T", 3.0)  # same value at the shared node → compatible
    b[0].set_value(n2, "T", 9.0)

    m = pyrucast.node_field.merge(a, b)
    assert m.node_count == 3
    assert m.value(n0, "T") == 5.0
    assert m.value(n1, "T") == 3.0
    assert m.value(n2, "T") == 9.0

    # Conflicting value at the shared node → error.
    b[0].set_value(n1, "T", 7.0)
    try:
        pyrucast.node_field.merge(a, b)
    except RuntimeError:
        pass
    else:
        raise AssertionError("expected RuntimeError on conflicting merge")


def test_restrict_to_mesh_subset():
    c, nodes, sm = _poi1_with(3)
    f = pyrucast.NodeField(sm, ["T"])
    for i, n in enumerate(nodes):
        f[0].set_value(n, "T", float(i + 1))

    # Mesh covering only nodes[0] and nodes[2].
    mesh = pyrucast.Mesh(c, "POI1")
    mesh.unit().add_cell([nodes[0]])
    mesh.unit().add_cell([nodes[2]])

    r = pyrucast.node_field.restrict(f, mesh)
    assert r.node_count == 2
    assert r.value(nodes[0], "T") == 1.0
    assert r.value(nodes[2], "T") == 3.0


def test_restrict_takes_the_components_of_the_zones_sharing_a_node():
    """`T` on `a`, `p` on `b`, no node in common: each submesh of the target
    takes the components found at its nodes; one holding none gives no zone,
    and so does a mesh on another `Coords`."""
    _, nodes, _ = _poi1_with(5)
    a, b, ab, none = (
        pyrucast.mesh.poi1_from_nodes(ns)
        for ns in (nodes[0:2], nodes[2:4], nodes[1:3], nodes[4:])
    )
    field = pyrucast.NodeField(a, [("T", 3.0)]) | pyrucast.NodeField(b, [("p", 4.0)])
    r = pyrucast.node_field.restrict(field, a | b | ab | none)
    assert [z.components() for z in r] == [["T"], ["p"], ["T", "p"]]
    assert r[2].value(nodes[1], "p") == 0.0  # present, not read
    other = pyrucast.Coords(1)
    elsewhere = pyrucast.mesh.poi1_from_nodes([other.add_node([0.0])])
    assert len(pyrucast.node_field.restrict(field, elsewhere)) == 0


def test_restrict_twice_to_element_mesh_is_subtractable():
    """Two restricts onto the *same* element (TRI3) mesh land on its cached
    POI1 companion, so they subtract node-by-node rather than passing through
    as two disjoint zones."""
    c = pyrucast.Coords(2)
    a = c.add_node([0.0, 0.0])
    b = c.add_node([1.0, 0.0])
    d = c.add_node([0.0, 1.0])
    tri = pyrucast.Mesh(c, "TRI3")
    tri.unit().add_cell([a, b, d])

    def field(va, vb, vd):
        sm = pyrucast.Mesh(c, "POI1")
        for n in (a, b, d):
            sm.unit().add_cell([n])
        f = pyrucast.NodeField(sm, ["v"])
        f[0].set_value(a, "v", va)
        f[0].set_value(b, "v", vb)
        f[0].set_value(d, "v", vd)
        return f

    a2 = pyrucast.node_field.restrict(field(1.0, 2.0, 3.0), tri)
    b2 = pyrucast.node_field.restrict(field(0.5, 0.5, 0.5), tri)

    # Shared support ⇒ genuine difference (else a2's values would pass through).
    diff = a2 - b2
    assert diff.value(a, "v") == 0.5
    assert diff.value(b, "v") == 1.5
    assert diff.value(d, "v") == 2.5


def test_restrict_like_lands_on_target_support():
    c, nodes, sm = _poi1_with(3)

    # Target: nodes[0], nodes[1], components [u_x, u_y].
    tmesh = pyrucast.Mesh(c, "POI1")
    tmesh.unit().add_cell([nodes[0]])
    tmesh.unit().add_cell([nodes[1]])
    target = pyrucast.NodeField(tmesh, ["u_x", "u_y"])

    # Source (`du`-like): all 3 nodes, extra `lambda` component (multiplier).
    source = pyrucast.NodeField(sm, ["u_x", "u_y", "lambda"])
    source[0].set_value(nodes[0], "u_x", 1.0)
    source[0].set_value(nodes[1], "u_y", 2.0)
    source[0].set_value(nodes[2], "u_x", 9.0)  # node dropped
    source[0].set_value(nodes[0], "lambda", 7.0)  # component dropped

    r = pyrucast.node_field.restrict_like(source, target)
    assert r.node_count == 2
    assert r.value(nodes[0], "u_x") == 1.0
    assert r.value(nodes[1], "u_y") == 2.0
    assert r.value(nodes[1], "u_x") == 0.0  # absent → 0

    # Lands on target's own support ⇒ the `+` operator applies directly.
    s = target + r
    assert s.value(nodes[0], "u_x") == 1.0
    assert s.value(nodes[1], "u_y") == 2.0


def test_restrict_and_restrict_like_give_an_empty_field_for_an_empty_field():
    """An empty field carries nothing: both restrictions give an empty field,
    which the arithmetic operators pass over. An empty target or mesh gives
    an empty field too."""
    _c, _nodes, sm = _poi1_with(2)
    target = pyrucast.NodeField(sm, [("u_x", 3.0)])
    nothing = target["lambda"]
    assert len(pyrucast.node_field.restrict_like(nothing, target)) == 0
    assert len(pyrucast.node_field.restrict(nothing, sm)) == 0
    assert len(pyrucast.node_field.restrict_like(target, nothing)) == 0
    moved = target + pyrucast.node_field.restrict_like(nothing, target)
    assert moved.max("u_x") == moved.min("u_x") == 3.0


# ─── min / max ───────────────────────────────────────────────────────────────


def test_min_max_per_component():
    _c, nodes, sm = _poi1_with(3)
    f = pyrucast.NodeField(sm, ["U", "V"])
    for i, n in enumerate(nodes):
        f[0].set_value(n, "U", float(i + 1))  # 1, 2, 3
        f[0].set_value(n, "V", -float(i + 1))  # -1, -2, -3
    # Zone view and aggregate agree on a single-zone field.
    assert f[0].min("U") == 1.0
    assert f.min("U") == 1.0
    assert f.max("U") == 3.0
    assert f.min("V") == -3.0
    assert f.max("V") == -1.0
    try:
        f.min("missing")
    except RuntimeError:
        pass
    else:
        raise AssertionError("expected RuntimeError for unknown component")


def test_min_max_without_component_pool_every_component():
    _c, nodes, sm = _poi1_with(3)
    f = pyrucast.NodeField(sm, ["U", "V"])
    for i, n in enumerate(nodes):
        f[0].set_value(n, "U", float(i + 1))  # 1, 2, 3
        f[0].set_value(n, "V", -float(i + 1))  # -1, -2, -3
    # Without a component: the smallest (resp. largest) value of the whole field.
    assert f[0].min() == -3.0  # in V
    assert f[0].max() == 3.0  # in U
    assert f.min() == -3.0
    assert f.max() == 3.0


def test_min_max_fold_across_zones():
    _c, nodes, mesh = _two_zone_mesh()
    f = pyrucast.NodeField(mesh, ["T"])
    f[0].set_value(nodes[0], "T", -2.0)
    f[1].set_value(nodes[3], "T", 5.0)
    assert f.min("T") == -2.0
    assert f.max("T") == 5.0
    # Without a component, the reduction crosses the zones too.
    assert f.min() == -2.0
    assert f.max() == 5.0


# ─── consolidate_node ────────────────────────────────────────────────────────


def test_consolidate_node_keeps_distinct_supports_separate():
    # Fusion is by support handle: the two TRI3 zones live on distinct
    # SubMeshes, so consolidate_node keeps both — but the shared interface node
    # (same value) passes the cross-support check.
    _c, nodes, mesh = _two_zone_mesh()
    f = pyrucast.NodeField(mesh, ["T"])
    f[0].set_value(nodes[0], "T", 1.0)
    f[0].set_value(nodes[1], "T", 2.0)
    f[1].set_value(nodes[1], "T", 2.0)  # interface: same value
    f[1].set_value(nodes[3], "T", 4.0)

    g = pyrucast.node_field.consolidate(f)
    assert len(g) == 2
    assert g.node_count == 4
    assert g.value(nodes[1], "T") == 2.0
    assert g.value(nodes[3], "T") == 4.0


def test_consolidate_node_rejects_incoherent_field():
    _c, nodes, mesh = _two_zone_mesh()
    f = pyrucast.NodeField(mesh, ["T"])
    f[0].set_value(nodes[1], "T", 1.0)
    f[1].set_value(nodes[1], "T", 2.0)
    try:
        pyrucast.node_field.consolidate(f)
    except RuntimeError:
        pass
    else:
        raise AssertionError("expected RuntimeError on incoherent field")


def test_consolidate_node_keeps_distinct_component_sets_separate():
    _c, _nodes, mesh = _two_zone_mesh()
    f = pyrucast.NodeField.with_components_per_submesh(mesh, [["T"], ["UX", "UY"]])
    g = pyrucast.node_field.consolidate(f)
    assert len(g) == 2
    assert g.components() == ["T", "UX", "UY"]


def test_subfield_union_subfield_builds_aggregate():
    # The original report: `SubNodeField | SubNodeField` must work, building a
    # NodeField (distinct supports here → two zones).
    _c, _nodes, mesh = _two_zone_mesh()
    sa = pyrucast.NodeField(mesh[0], ["T"])[0]
    sb = pyrucast.NodeField(mesh[1], ["P"])[0]
    f = sa | sb
    assert len(f) == 2
    assert f.components() == ["T", "P"]


# ─── Arithmetic operators (binary, strict) ───────────────────────────────────


def _two_poi1_zones():
    """Two single-node POI1 zones on distinct supports, same Coords."""
    c = pyrucast.Coords(1)
    n0 = c.add_node([0.0])
    n1 = c.add_node([1.0])
    za = pyrucast.Mesh(c, "POI1")
    za.unit().add_cell([n0])
    zb = pyrucast.Mesh(c, "POI1")
    zb.unit().add_cell([n1])
    return c, [n0, n1], za, zb


def test_subfield_plus_subfield_same_support():
    # Two node fields on the *same* POI1 mesh share the support handle.
    _c, nodes, sm = _poi1_with(2)
    a = pyrucast.NodeField(sm, ["T"])[0]
    b = pyrucast.NodeField(sm, ["T"])[0]
    a.set_value(nodes[0], "T", 1.0)
    a.set_value(nodes[1], "T", 2.0)
    b.set_value(nodes[0], "T", 10.0)
    b.set_value(nodes[1], "T", 20.0)
    s = a + b
    assert s.value(nodes[0], "T") == 11.0
    assert s.value(nodes[1], "T") == 22.0


def test_subfield_plus_subfield_disjoint_components_passes_through():
    # Union/passthrough arithmetic: disjoint components each pass through raw,
    # no error (mirrors the Rust `subfield_operator_uses_union_passthrough`).
    _c, nodes, sm = _poi1_with(1)
    a = pyrucast.NodeField(sm, ["T"])[0]
    a.set_value(nodes[0], "T", 5.0)
    b = pyrucast.NodeField(sm, ["P"])[0]
    b.set_value(nodes[0], "P", 9.0)
    s = a + b
    assert s.components() == ["T", "P"]
    assert s.value(nodes[0], "T") == 5.0
    assert s.value(nodes[0], "P") == 9.0


def test_field_plus_field_same_decomposition():
    _c, nodes, sm = _poi1_with(2)
    a = pyrucast.NodeField(sm, ["T"])
    b = pyrucast.NodeField(sm, ["T"])
    a[0].set_value(nodes[0], "T", 1.0)
    b[0].set_value(nodes[0], "T", 5.0)
    s = a + b
    assert s.value(nodes[0], "T") == 6.0


def test_field_scalar_and_per_component():
    _c, nodes, sm = _poi1_with(2)
    f = pyrucast.NodeField(sm, ["T"])
    f[0].set_value(nodes[0], "T", 1.0)
    g = f * 3.0
    assert g.value(nodes[0], "T") == 3.0
    assert f.value(nodes[0], "T") == 1.0  # original untouched
    f.add_to_component("T", 100.0)
    assert f.value(nodes[0], "T") == 101.0


def test_field_plus_subfield_targets_matching_zone():
    _c, nodes, za, zb = _two_poi1_zones()
    f = pyrucast.NodeField(za, ["T"]) | pyrucast.NodeField(zb, ["T"])
    assert len(f) == 2
    f[0].set_value(nodes[0], "T", 1.0)
    f[1].set_value(nodes[1], "T", 7.0)
    sub = pyrucast.NodeField(za, ["T"])[0]  # same support as zone 0
    sub.set_value(nodes[0], "T", 10.0)
    g = f + sub
    assert len(g) == 2
    assert g.value(nodes[0], "T") == 11.0  # matching zone updated
    assert g.value(nodes[1], "T") == 7.0  # other zone unchanged


def test_op_bad_operand_raises_type_error():
    _c, _nodes, sm = _poi1_with(1)
    f = pyrucast.NodeField(sm, ["T"])
    for bad_lhs in (f, f[0]):
        try:
            bad_lhs + "nope"
        except TypeError:
            pass
        else:
            raise AssertionError("expected TypeError for str operand")


def test_support_is_the_zone_the_field_was_built_on():
    # The support handed back is a POI1 zone whose cells name exactly the
    # nodes the field was built on — read from the support's own cells.
    _c, nodes, mesh = _poi1_with(3)
    f = pyrucast.NodeField(mesh, ["T"])
    support = f[0].support()
    assert support.element_type == "POI1"
    ids = sorted(n.id for cell in support for n in cell)
    assert ids == sorted(n.id for n in nodes)
    # Shared, not copied: a field built on it combines node by node with f.
    assert len(pyrucast.NodeField(f.support(), ["T"]) + f) == 1


def test_support_lists_one_support_per_zone():
    # Two zones on one support: the mesh lists it twice, zone i ↔ support i.
    _c, _nodes, mesh = _poi1_with(3)
    two = pyrucast.NodeField(mesh, ["T"])
    two.add_sub(pyrucast.NodeField(mesh, ["q"])[0])
    support = two.support()
    assert len(support) == 2
    for i in range(2):
        assert len(support[i] | two[i].support()) == 1  # the same zone
    assert len(support | support) == 1  # the union keeps it once


def _square(n):
    """An n×n grid of QUA4 on the unit square: (mesh, nodes row by row)."""
    c = pyrucast.Coords(2)
    nodes = [c.add_node([i / n, j / n]) for j in range(n + 1) for i in range(n + 1)]
    mesh = pyrucast.Mesh(c, "QUA4")
    for j in range(n):
        for i in range(n):
            k = j * (n + 1) + i
            mesh.unit().add_cell(
                [nodes[k], nodes[k + 1], nodes[k + n + 2], nodes[k + n + 1]]
            )
    return mesh, nodes


def test_project_carries_a_field_onto_another_mesh():
    """A linear field T = 1 + 2x − y, projected by the cells of a coarse grid
    onto the nodes of a finer one shifted half out of it (another Coords):
    exact inside, zero outside — a patch — and the method gives the same."""
    mesh, nodes = _square(2)
    field = pyrucast.NodeField(mesh, ["T"])
    for n in nodes:
        x, y = n.position()
        field[0].set_value(n, "T", 1.0 + 2.0 * x - y)
    finer, fine_nodes = _square(5)
    shift = pyrucast.NodeField(finer, ["u_x", "u_y"])
    for n in fine_nodes:
        shift[0].set_value(n, "u_x", 0.5)
    pyrucast.coords.displace(shift)

    carried = pyrucast.node_field.project(field, mesh, finer)
    assert carried.components() == ["T"]
    for n in fine_nodes:
        x, y = n.position()
        expected = 1.0 + 2.0 * x - y if x <= 1.0 else 0.0
        assert carried.value(n, "T") == pytest.approx(expected, abs=1e-12)
    method = field.project(mesh, finer, tol=1e-6)
    for n in fine_nodes:
        assert method.value(n, "T") == carried.value(n, "T")


def test_project_refuses_a_field_off_its_mesh():
    mesh, _ = _square(1)
    other, _ = _square(1)
    field = pyrucast.NodeField(mesh, ["T"])
    with pytest.raises(RuntimeError, match="different Coords"):
        pyrucast.node_field.project(field, other, mesh)


def test_a_scalar_on_the_left_mirrors_the_right():
    c = pyrucast.Coords(1)
    a, b = c.add_node([0.0]), c.add_node([1.0])
    f = pyrucast.NodeField(a | b, ["T"])
    f[0].set_value(a, "T", 1.5)
    assert (2.0 * f).value(a, "T") == (f * 2.0).value(a, "T") == 3.0
    assert (2.0 + f).value(a, "T") == (f + 2.0).value(a, "T") == 3.5
    # Not commutative: the scalar on the left is the left operand.
    assert (1.0 - f).value(a, "T") == -0.5
    assert (3.0 / f).value(a, "T") == 2.0
    assert (4.0**f).value(a, "T") == 8.0  # 4 ** 1.5
    assert (-f).value(a, "T") == -1.5
    zone = f[0]
    assert [(2 * zone).value(a, "T"), (2 + zone).value(a, "T")] == [3.0, 3.5]
    assert [(1 - zone).value(a, "T"), (3 / zone).value(a, "T")] == [-0.5, 2.0]
    assert [(4**zone).value(a, "T"), (-zone).value(a, "T")] == [8.0, -1.5]
    for call in (
        lambda: "x" * f,
        lambda: "x" + f,
        lambda: "x" ** f,
        lambda: "x" - zone,
        lambda: "x" / zone,
        lambda: "x" ** zone,
    ):
        with pytest.raises(TypeError):
            call()


def test_set_uniform_sets_one_component_on_every_node():
    c = pyrucast.Coords(1)
    a, b = c.add_node([0.0]), c.add_node([1.0])
    f = pyrucast.NodeField(a | b, ["T", "q"])
    f[0].set_value(a, "q", 7.0)
    f[0].set_uniform("T", 20.0)
    assert [f.value(a, "T"), f.value(b, "T")] == [20.0, 20.0]
    assert [f.value(a, "q"), f.value(b, "q")] == [7.0, 0.0]  # q untouched
    with pytest.raises(RuntimeError, match="unknown component"):
        f[0].set_uniform("p", 1.0)


def _square_in_two():
    """A unit square cut along its diagonal into two TRI3 zones sharing nodes
    1 and 2: (left, right, both, nodes)."""
    c = pyrucast.Coords(2)
    n = [c.add_node(p) for p in ([0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0])]
    left = pyrucast.Mesh(c, "TRI3")
    left.unit().add_cell([n[0], n[1], n[2]])
    right = pyrucast.Mesh(c, "TRI3")
    right.unit().add_cell([n[1], n[3], n[2]])
    return left, right, left | right, n


def test_a_node_two_zones_share_counts_once():
    _, _, both, _ = _square_in_two()
    u = pyrucast.NodeField(both, ["T"])
    u.add_to_component("T", 1.0)
    # Four nodes, two of them in both zones: each counted once.
    assert u.sum("T") == 4.0
    assert pyrucast.measure.xtx(u) == 4.0
    assert pyrucast.measure.xty(u, u) == 4.0


def test_xty_multiplies_the_components_paired():
    """The work of a force along a displacement: u_x by f_x, u_y by f_y, on
    the four nodes of two zones sharing two of them."""
    _, _, both, _ = _square_in_two()
    du = pyrucast.NodeField(both, [("u_x", 2.0), ("u_y", 3.0)])
    f = pyrucast.NodeField(both, [("f_x", 10.0), ("f_y", -1.0)])
    pairs = [("u_x", "f_x"), ("u_y", "f_y")]
    assert pyrucast.measure.xty(du, f, pairs) == 4 * (20.0 - 3.0)
    # By name nothing pairs; a component may enter several products.
    assert pyrucast.measure.xty(du, f) == 0.0
    assert pyrucast.measure.xty(du, f, [("u_x", "f_x"), ("u_x", "f_y")]) == 4 * 18.0
    # A pair one side does not carry adds nothing.
    assert pyrucast.measure.xty(du, f, [("u_x", "T")]) == 0.0
    # A zone alone: three nodes.
    assert pyrucast.measure.xty(du[0], f[0], pairs) == 3 * 17.0


def test_xtx_ignores_a_component_the_field_does_not_carry():
    _, _, both, _ = _square_in_two()
    u = pyrucast.NodeField(both, [("T", 1.0)])
    assert pyrucast.measure.xtx(u, ["T", "nope"]) == 4.0
    assert pyrucast.measure.xtx(u, ["nope"]) == 0.0
    assert pyrucast.measure.xtx(u[0], ["nope"]) == 0.0


def test_regions_meeting_at_a_node_are_brought_onto_the_same_supports_first():
    left, right, both, n = _square_in_two()
    g = pyrucast.NodeField(left, ["T"])
    g.add_to_component("T", 1.0)
    d = pyrucast.NodeField(right, ["T"])
    d.add_to_component("T", 2.0)
    # Side by side, n1 would read 1 in one zone and 2 in the other.
    with pytest.raises(RuntimeError, match="restrict_like"):
        g + d
    s = g.restrict(both) + d.restrict(both)
    assert [s[i].value(n[1], "T") for i in range(len(s))] == [3.0, 3.0]
    # A field on part of the zones, too: n1 would read 1 + 10 and 10.
    c = pyrucast.NodeField(both, ["T"])
    c.add_to_component("T", 10.0)
    with pytest.raises(RuntimeError, match="restrict_like"):
        g + c
    assert (pyrucast.node_field.restrict_like(g, c) + c).value(n[1], "T") == 11.0


def test_a_component_moved_on_every_zone_needs_no_check():
    _, _, both, n = _square_in_two()
    u = pyrucast.NodeField(both, ["u_x", "u_y"])
    u.add_to_component("u_y", 5.0)
    du = pyrucast.NodeField(both, ["u_x"])
    du.add_to_component("u_x", 1.0)
    s = u + du  # u_x computed in every zone, u_y passed through in every zone
    assert (s.value(n[1], "u_x"), s.value(n[1], "u_y")) == (1.0, 5.0)


def test_a_component_joins_a_support_once():
    left, _, _, _ = _square_in_two()
    f = pyrucast.NodeField(left, ["T"])
    with pytest.raises(RuntimeError, match="already carries T"):
        f.add_sub(pyrucast.NodeField(left, ["T", "q"])[0])
    f.add_sub(pyrucast.NodeField(left, ["q"])[0])  # another component: welcome
    assert len(f) == 2


def test_a_field_is_not_built_on_a_zone_listed_twice():
    left, _, _, _ = _square_in_two()
    fes = pyrucast.FiniteElementSpace(left) | pyrucast.FiniteElementSpace(left)
    twice = fes.mesh()  # one zone per subspace: the zone twice
    with pytest.raises(RuntimeError, match="zones 0 and 1"):
        pyrucast.NodeField(twice, ["T"])
    assert len(pyrucast.NodeField(twice | twice, ["T"])) == 1


def test_a_field_on_a_poi1_zone_listing_a_node_twice_lands_on_its_distinct_nodes():
    # [a, a, b]: a field cannot use it as its rows — b sits at row 2 but ranks
    # 1 among the distinct nodes. Like any zone, it gives its POI1 companion,
    # [a, b], and the field lands there; the zone itself stays unsealed.
    _c, (a, b), _ = _poi1_with(2)
    points = pyrucast.mesh.poi1_from_nodes([a, a, b])
    assert pyrucast.NodeField(points, ["T"]).node_count == 2
    positions = pyrucast.node_field.positions(points)
    assert positions.node_count == 2
    assert positions.value(b, "X") == 1.0
    assert not points[0].is_sealed


def test_norm_counts_a_node_two_zones_share_once():
    """Two zones sharing nodes n1 and n2, holding the same value in both:
    every order counts each node once, and the default is the Euclidean norm."""
    _, (n0, n1, n2, n3), mesh = _two_zone_mesh()
    f = pyrucast.NodeField(mesh, ["T"])
    f[0][n0, "T"], f[0][n1, "T"], f[0][n2, "T"] = 3.0, -4.0, 12.0
    f[1][n1, "T"], f[1][n3, "T"], f[1][n2, "T"] = -4.0, 0.0, 12.0
    assert f.norm(1) == 19.0  # 3 + 4 + 12 + 0
    assert f.norm() == 13.0  # √(9 + 16 + 144)
    assert f.norm() == math.sqrt(pyrucast.measure.xtx(f))
    assert f.norm(0) == 12.0
    assert f.norm(3) == pytest.approx((27 + 64 + 1728) ** (1 / 3))
    # A zone alone: n0, n1, n2.
    assert f[0].norm(1) == 19.0
    assert f[1].norm(1) == 16.0
    # Nothing carried, nothing measured.
    assert f.filter_components("nope").norm() == 0.0


@pytest.mark.parametrize("order", [0, 1, 2, 3])
def test_norm_does_not_hide_an_undefined_value(order):
    """One NaN among 1000 nodes, wherever it is, makes the norm NaN: compared
    to a precision, it is never below. The multiplier beside it is still
    measured alone, and so is the zone that does not carry the NaN."""
    c = pyrucast.Coords(dim=1)
    nodes = [c.add_node([float(i)]) for i in range(1000)]
    f = pyrucast.NodeField(
        pyrucast.mesh.poi1_from_nodes(nodes), [("T", 1.0), ("lambda", 2.0)]
    )
    last = pyrucast.mesh.poi1_from_nodes([c.add_node([1000.0])])
    both = f | pyrucast.NodeField(last, [("T", 5.0)])
    for node in (nodes[0], nodes[500], nodes[-1]):
        f[0][node, "T"] = math.nan
        assert math.isnan(f.norm(order))
        assert math.isnan(f.norm(order, ["T"]))
        assert math.isnan(both.norm(order))
        f[0][node, "T"] = 1.0
    f[0][nodes[500], "T"] = math.nan
    assert f.norm(order, ["lambda"]) == pytest.approx(
        2.0 * 1000 ** (1 / order) if order else 2.0
    )
    assert both[1].norm(order) == pytest.approx(5.0)


def test_norm_measures_the_components_named():
    """`components` keeps the norm to the components named: four distinct
    nodes hold T = 1, the multiplier is left out."""
    _, _nodes, mesh = _two_zone_mesh()
    f = pyrucast.NodeField(mesh, [("T", 1.0), ("lambda", 100.0)])
    assert f.norm(components=["T"]) == 2.0  # √4
    assert f.norm(1, ["T"]) == 4.0
    assert f.norm(0, ["T"]) == 1.0
    assert f.norm(0) == 100.0
    assert f.norm(components=["T", "lambda"]) == f.norm()
    assert f.norm(components=["T"]) == math.sqrt(pyrucast.measure.xtx(f, ["T"]))
    # A zone alone: n0, n1, n2.
    assert f[0].norm(1, ["T"]) == 3.0
    # A name the field does not carry is ignored.
    assert f.norm(components=["nope"]) == 0.0
    assert f.norm(components=["T", "nope"]) == 2.0


def test_restrict_onto_a_submesh_listed_twice_gives_one_zone():
    """A mesh listing one submesh twice (as `fes.mesh()` does for a zone two
    physics share): one zone, no error."""
    c = pyrucast.Coords(2)
    a = c.add_node([0.0, 0.0])
    b = c.add_node([1.0, 0.0])
    line = pyrucast.mesh.line(a, b, 2)
    twice = pyrucast.Mesh.empty()
    twice.add_subs(line)
    twice.add_subs(line)
    t = pyrucast.NodeField(line, [("T", 3.0)])
    r = pyrucast.node_field.restrict(t, twice)
    assert len(r) == 1
    assert r.value(a, "T") == 3.0
