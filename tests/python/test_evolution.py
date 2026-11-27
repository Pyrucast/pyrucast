"""Python tests for Evolution / SubEvolution — the three interpolations, the
names they read by, the supports of the laws, and the sharing of fields."""

import pyrucast
import pytest


def _temperature_field(values):
    """A single-zone POI1 NodeField of component 'T' holding `values`."""
    c = pyrucast.Coords(1)
    nodes = [c.add_node([float(i)]) for i in range(len(values))]
    mesh = pyrucast.Mesh(c, "POI1")
    for n in nodes:
        mesh.unit().add_cell([n])
    field = pyrucast.NodeField(mesh, ["T"])
    for n, v in zip(nodes, values):
        field[0].set_value(n, "T", v)
    return field, nodes


def _tri_and_qua():
    """An FE space of two subspaces: one TRI3 cell, one QUA4 cell."""
    c = pyrucast.Coords(2)
    n = [c.add_node(p) for p in ([0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0])]
    tri = pyrucast.Mesh(c, "TRI3")
    tri.unit().add_cell([n[0], n[1], n[2]])
    qua = pyrucast.Mesh(c, "QUA4")
    qua.unit().add_cell(n)
    return pyrucast.FiniteElementSpace(tri | qua)


# ─── Scalar interpolation ────────────────────────────────────────────────────


def test_scalar_interpolation_midpoint():
    se = pyrucast.SubEvolution([(0.0, 10.0), (1.0, 20.0)])
    assert se.interpolate_scalar(0.5) == 15.0


def test_aggregate_scalar_returns_list():
    e = pyrucast.Evolution([(0.0, 10.0), (1.0, 20.0)])
    assert e.interpolate_scalars(0.5) == [15.0]


def test_out_of_range_override():
    se = pyrucast.SubEvolution([(0.0, 10.0), (1.0, 20.0)])
    with pytest.raises(RuntimeError, match="outside the tabulated range"):
        se.interpolate_scalar(2.0)
    assert se.interpolate_scalar(2.0, out_of_range="clamp") == 20.0


# ─── Names ───────────────────────────────────────────────────────────────────


def test_types_round_trip():
    e = pyrucast.Evolution(
        [(0.0, 0.0), (1.0, 1.0)], abscissa_type="T", ordinate_type="young"
    )
    assert e.abscissa_type() == "T"
    assert e.ordinate_type() == "young"


def test_ordinate_type_rejected_on_field_evolution():
    field, _ = _temperature_field([1.0, 2.0])
    with pytest.raises(RuntimeError, match="scalar evolutions only"):
        pyrucast.Evolution([(0.0, field)], ordinate_type="oops")


def test_numbers_go_to_the_default_names():
    # A number is the variable absc1, a tuple absc1, absc2, …
    curve = pyrucast.SubEvolution([(0.0, 10.0), (1.0, 20.0)])
    table = pyrucast.SubEvolution([((0.0, 0.0), 1.0), ((1.0, 1.0), 3.0)])
    assert (curve.abscissa_type(), curve.ordinate_type()) == ("absc1", "value")
    assert table.abscissa_type() == ("absc1", "absc2")
    assert curve.interpolate_scalar(0.5) == 15.0
    assert table.interpolate_scalar((1.0, 1.0)) == 3.0
    # Named curves read their names, never the default ones.
    named = pyrucast.SubEvolution([(0.0, 10.0), (1.0, 20.0)], abscissa_type="T")
    with pytest.raises(RuntimeError, match="reads 'T'; the input gives 'absc1'"):
        named.interpolate_scalar(0.5)
    pair = pyrucast.SubEvolution(
        [((0.0, 0.0), 1.0), ((1.0, 1.0), 3.0)], abscissa_type=("T", "t")
    )
    with pytest.raises(
        RuntimeError, match="reads 'T'; the input gives 'absc1', 'absc2'"
    ):
        pair.interpolate_scalar((1.0, 1.0))
    assert pair.interpolate_scalar([("t", 1.0), ("T", 1.0)]) == 3.0


# ─── Field-through-curve (transfer function) ─────────────────────────────────


def test_interpolate_field_maps_pointwise():
    # E(T) doubling curve, named on both axes.
    law = pyrucast.Evolution(
        [(0.0, 0.0), (10.0, 20.0)], abscissa_type="T", ordinate_type="E"
    )
    temperature, nodes = _temperature_field([0.0, 5.0, 10.0])
    young = law.interpolate_node_field(temperature)
    assert young.components() == ["E"]
    assert young[0].value(nodes[0], "E") == 0.0
    assert young[0].value(nodes[1], "E") == 10.0
    assert young[0].value(nodes[2], "E") == 20.0


def test_interpolate_field_type_mismatch():
    # The law reads 'P'; the field carries 'T'.
    law = pyrucast.Evolution([(0.0, 0.0), (1.0, 1.0)], abscissa_type="P")
    temperature, _ = _temperature_field([0.5])
    with pytest.raises(RuntimeError, match="reads 'P'; the input gives 'T'"):
        law.interpolate_node_field(temperature)


def test_an_unnamed_law_reads_its_default_name():
    law = pyrucast.Evolution([(0.0, 0.0), (1.0, 1.0)])
    temperature, _ = _temperature_field([0.5])
    with pytest.raises(RuntimeError, match="reads 'absc1'"):
        law.interpolate_node_field(temperature)


def test_two_laws_of_one_component_are_refused():
    # Two laws, no ordinate named: both would write `value`.
    agg = pyrucast.SubEvolution(
        [(0.0, 0.0), (1.0, 1.0)], abscissa_type="T"
    ) | pyrucast.SubEvolution([(0.0, 0.0), (1.0, 1.0)], abscissa_type="T")
    temperature, _ = _temperature_field([0.5])
    with pytest.raises(RuntimeError, match="two curves give the component 'value'"):
        agg.interpolate_node_field(temperature)


def test_sub_evolution_interpolate_field():
    curve = pyrucast.SubEvolution(
        [(0.0, 0.0), (10.0, 20.0)], abscissa_type="T", ordinate_type="E"
    )
    temperature, nodes = _temperature_field([2.5])
    out = curve.interpolate_node_field(temperature[0])
    assert out.components() == ["E"]
    assert out.value(nodes[0], "E") == 5.0


@pytest.mark.parametrize(
    "method, wanted, refused",
    [
        ("interpolate_scalars", list, "node"),
        ("interpolate_node_field", pyrucast.NodeField, "element"),
        ("interpolate_element_field", pyrucast.ElementField, "node"),
    ],
)
def test_the_output_kind_names_the_interpolation(method, wanted, refused):
    fes = _tri_and_qua()
    temperature, _ = _temperature_field([20.0])
    law = pyrucast.Evolution(
        [(20.0, 1.0), (320.0, 2.0)], abscissa_type="T", ordinate_type="k"
    )
    inputs = {
        "interpolate_scalars": [("T", 170.0)],
        "interpolate_node_field": temperature,
        "interpolate_element_field": pyrucast.ElementField(fes, [("T", 170.0)]),
    }
    assert isinstance(getattr(law, method)(inputs[method]), wanted)
    # An input of another kind is refused.
    other = temperature if refused == "node" else inputs["interpolate_element_field"]
    with pytest.raises((TypeError, RuntimeError)):
        getattr(law, method)(other)


def test_a_support_spreads_a_law_over_every_subspace():
    fes = _tri_and_qua()
    law = pyrucast.Evolution(
        [(20.0, 210e3), (320.0, 190e3)],
        abscissa_type="T",
        ordinate_type="E",
        support=fes,
    )
    assert len(law) == 2
    assert all(law[i].support() is not None for i in range(2))
    zones = law.interpolate_element_field([("T", 170.0)])
    assert len(zones) == 2
    assert all(abs(z.value(0, 0, "E") - 200e3) < 1e-6 for z in zones)


def test_an_evolution_shares_its_fields(tmp_path):
    # A field changed after the construction is read by the evolution.
    cold, nodes = _temperature_field([20.0])
    hot = cold * 1.0  # a value of its own
    hot[0].set_value(nodes[0], "T", 120.0)
    e = pyrucast.Evolution([(0.0, cold), (1.0, hot)], abscissa_type="t")
    hot[0].set_value(nodes[0], "T", 220.0)
    assert e.interpolate_node_field([("t", 0.5)])[0].value(nodes[0], "T") == 120.0
    # Saved together, the evolution and its field come back shared.
    path = tmp_path / "shared.pyrucast"
    pyrucast.save(str(path), {"evolution": e, "hot": hot})
    back = pyrucast.load(str(path))
    back["hot"][0].set_uniform("T", 320.0)  # the nodes are the file's own
    later = back["evolution"].interpolate_node_field([("t", 1.0)])
    assert later[0].max("T") == 320.0


# ─── Accessors ───────────────────────────────────────────────────────────────


def test_abscissas_are_the_samples_sorted():
    # Samples given out of order: the curve stores them by increasing abscissa,
    # which interpolation confirms independently (0.5 lies between 0 and 1).
    se = pyrucast.SubEvolution([(2.0, 1.0), (0.0, 3.0), (1.0, 2.0)])
    assert se.abscissas() == [0.0, 1.0, 2.0]
    assert se.interpolate_scalar(0.5) == 2.5


@pytest.mark.parametrize(
    "policy, beyond",
    [("clamp", 20.0), ("extrapolate", 30.0)],
)
def test_out_of_range_names_the_policy_it_applies(policy, beyond):
    # The name read back is the one whose behaviour the curve shows past its
    # last abscissa: 10 → 20 over [0, 1], evaluated at 2.
    steps = [(0.0, 10.0), (1.0, 20.0)]
    se = pyrucast.SubEvolution(steps, out_of_range=policy)
    e = pyrucast.Evolution(steps, out_of_range=policy)
    assert se.out_of_range == policy
    assert e[0].out_of_range == policy
    assert se.interpolate_scalar(2.0) == beyond
    assert e.interpolate_scalars(2.0) == [beyond]


def test_each_curve_of_an_evolution_applies_its_own_policy():
    # Past the last abscissa (2 over [0, 1]): the clamped curve 1 → 2 holds 2,
    # the extrapolated curve 3 → 4 goes on to 5, the default one raises. The
    # union, then a slice, keep each curve's behaviour.
    clamped = pyrucast.SubEvolution([(0.0, 1.0), (1.0, 2.0)], out_of_range="clamp")
    extended = pyrucast.SubEvolution(
        [(0.0, 3.0), (1.0, 4.0)], out_of_range="extrapolate"
    )
    strict = pyrucast.SubEvolution([(0.0, 5.0), (1.0, 6.0)])
    both = clamped | extended
    assert both.interpolate_scalars(2.0) == [2.0, 5.0]
    assert (both | strict)[:2].interpolate_scalars(2.0) == [2.0, 5.0]
    with pytest.raises(RuntimeError, match="outside the tabulated range"):
        (both | strict).interpolate_scalars(2.0)
    assert not hasattr(both, "out_of_range")


def test_out_of_range_defaults_to_error():
    se = pyrucast.SubEvolution([(0.0, 10.0), (1.0, 20.0)])
    assert se.out_of_range == "error"
    with pytest.raises(RuntimeError, match="outside the tabulated range"):
        se.interpolate_scalar(2.0)
