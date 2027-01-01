"""Nodes and objects of two `Coords` are never mixed by node number.

An id only names a node inside its own `Coords`; in another one the same
number is some other node. Every API that takes a `Node` and keeps or looks
up its id — a cell, a node union, a field value, a matrix entry, a constraint
right-hand side — must therefore refuse a node from another `Coords` rather
than silently use whichever node carries that number there.

The same refusal covers whole objects: two operands built on two different
`Coords` — a matrix sum, `k * x`, `gradient`, `interp_to_gauss`, `solve`,
`measure.xty` — and a field read at the node numbers of an object on another
`Coords` — by `deformation`, `strain`, `integral` — are refused once per call
with "mismatched Coords", instead of mixing node numbers silently.
"""

import pyrucast
import pytest


@pytest.fixture
def setup():
    """Two Coords, two nodes each; `a` here and `x` there share id 0."""
    c = pyrucast.Coords(2)
    a, b = c.add_node([0.0, 0.0]), c.add_node([1.0, 0.0])
    other = pyrucast.Coords(2)
    x, y = other.add_node([5.0, 5.0]), other.add_node([6.0, 5.0])
    assert x.id == a.id
    return c, a, b, x, y


def _refused(call):
    with pytest.raises(RuntimeError, match="another Coords|mismatched Coords"):
        call()


def _bar(n, k):
    """A heat bar on its own `Coords`: stiffness matrix and nodal positions."""
    c = pyrucast.Coords(1)
    n0, n1 = c.add_node([0.0]), c.add_node([float(n)])
    mesh = pyrucast.mesh.line(n0, n1, n)
    fes = pyrucast.FiniteElementSpace(mesh)
    heat = pyrucast.model.heat_conduction(fes)
    imposed = pyrucast.model.dirichlet(pyrucast.mesh.poi1_from_nodes([n0]), heat, "T")
    system = heat | imposed
    material = pyrucast.element_field.material_field(system, [("k", k)])
    positions = pyrucast.node_field.positions(mesh).rename_component("X", "T")
    return c, fes, pyrucast.matrix.stiffness(system, material), positions


@pytest.fixture
def bars():
    """Two heat bars on two distinct `Coords`; node numbers overlap, nodes are
    not shared.

    Bar A spans [0, 2], bar B spans [0, 4]: node 1 sits at x = 2 in A and at
    x = 4 in B — the same number, two worlds.
    """
    a, b = _bar(2, 2.0), _bar(4, 5.0)
    assert a[0] is not b[0]
    return a, b


def test_mesh_refuses_a_foreign_node(setup):
    c, a, b, x, _ = setup
    mesh = pyrucast.Mesh(c, "POI1")
    _refused(lambda: mesh.unit().add_cell([x]))
    assert mesh.cell_count == 0
    assert c.refcount(a.id) == 1  # nothing counted on the homonym
    _refused(lambda: a | x)
    _refused(lambda: (a | b) | x)
    _refused(lambda: pyrucast.mesh.poi1_from_nodes([a, x]))


def test_node_field_refuses_a_foreign_node(setup):
    _, a, b, x, y = setup
    f = pyrucast.NodeField(a | b, [("T", 7.0)])
    zone = f[0]
    for call in (
        lambda: f.value(x, "T"),
        lambda: f.values([a, x], "T"),
        lambda: f.values(x | y, "T"),
        lambda: zone.value(x, "T"),
        lambda: zone[x, "T"],
        lambda: zone.get_by_node(x, 0),
    ):
        _refused(call)
    assert f.values([a, b], "T") == [7.0, 7.0]


def test_matrix_refuses_a_foreign_node(setup):
    _, a, b, x, _ = setup
    support = a | b
    k = pyrucast.Matrix.block(support, support, ["q"], ["T"], symmetry="full")
    _refused(lambda: k[0].add_entry(x, "q", a, "T", 1.0))
    _refused(lambda: k[0].add_entry(a, "q", x, "T", 1.0))
    k[0].add_entry(a, "q", a, "T", 2.0)
    _refused(lambda: k[0].get(a, "q", x, "T"))
    _refused(lambda: k.get(x, "q", a, "T"))
    assert k.get(a, "q", a, "T") == 2.0
    # An empty matrix has no Coords to check against: it still reads zero.
    assert pyrucast.Matrix().get(x, "q", x, "T") == 0.0


def test_constraint_rhs_refuses_a_foreign_node():
    c = pyrucast.Coords(1)
    n0, n1 = c.add_node([0.0]), c.add_node([1.0])
    mesh = pyrucast.Mesh(c, "SEG2")
    mesh.unit().add_cell([n0, n1])
    target = pyrucast.model.heat_conduction(pyrucast.FiniteElementSpace(mesh))
    d = pyrucast.model.dirichlet(pyrucast.mesh.poi1_from_nodes([n0]), target, "T")
    z = pyrucast.Coords(1).add_node([0.0])
    _refused(lambda: d.constraint_rhs([(z, 1.0)]))
    assert d.constraint_rhs([(n0, 1.0)]).components() == ["imposed"]


def test_matrix_sum_refuses_two_coords(bars):
    (ca, _, ka, _), (_, _, kb, _) = bars
    # The same Coords still add: k + k is 2k.
    assert (ka + ka).norm() == 2 * ka.norm()
    _refused(lambda: ka + kb)
    _refused(lambda: ka - kb)
    # A permutation on the first Coords: the refusal stands where the sum
    # would otherwise index the permutation out of bounds.
    ca.set_permutation([3, 2, 1, 0])
    _refused(lambda: ka + kb)


def test_mul_field_refuses_two_coords(bars):
    (_, _, ka, xa), (_, _, _, xb) = bars
    _refused(lambda: ka * xb)
    # The matrix's own field stands on its Coords: the product works.
    assert (ka * xa).node_count > 0


def test_gradient_refuses_two_coords(bars):
    (_, fes_a, _, xa), (_, _, _, xb) = bars
    _refused(lambda: pyrucast.element_field.gradient(xb, fes_a))
    assert "grad_T_x" in pyrucast.element_field.gradient(xa, fes_a).components()


def test_interp_to_gauss_refuses_two_coords(bars):
    (_, fes_a, _, xa), (_, _, _, xb) = bars
    _refused(lambda: pyrucast.element_field.interp_to_gauss(xb, fes_a))
    assert "T" in pyrucast.element_field.interp_to_gauss(xa, fes_a).components()


def test_solve_refuses_a_rhs_on_another_coords(bars):
    (_, _, ka, xa), (_, _, _, xb) = bars
    # The well-posed system solves against a right-hand side on its own Coords.
    pyrucast.solver.solve(ka, xa)
    # A right-hand side on another Coords shares the node numbers, not the
    # nodes: refused before the system is solved.
    _refused(lambda: pyrucast.solver.solve(ka, xb))


def test_measure_xty_refuses_two_coords(bars):
    (_, _, _, xa), (_, _, _, xb) = bars
    _refused(lambda: pyrucast.measure.xty(xa, xb))
    assert pyrucast.measure.xty(xa, xa) > 0.0


def test_integral_refuses_two_coords(bars):
    (_, fes_a, _, xa), (_, _, _, xb) = bars
    # The bar's own field integrates over its own cells.
    assert pyrucast.measure.integral(xa, "T", fes_a) > 0.0
    # A field on another Coords shares the node numbers, not the nodes: the
    # quadrature would read the wrong temperatures.
    _refused(lambda: pyrucast.measure.integral(xb, "T", fes_a))


def test_deformation_refuses_two_coords():
    c = pyrucast.Coords(2)
    a, b, d = c.add_node([0.0, 0.0]), c.add_node([1.0, 0.0]), c.add_node([0.0, 1.0])
    mesh = pyrucast.Mesh(c, "TRI3")
    mesh.unit().add_cell([a, b, d])
    fes = pyrucast.FiniteElementSpace(mesh)
    support = pyrucast.mesh.poi1_from_nodes([a, b, d])
    u = pyrucast.NodeField(
        support, ["u_x", "u_y"], values=[[0.0, 0.0], [1.0, 0.0], [0.0, 0.5]]
    )
    # The field's own Coords: eps_xx = du_x/dx = 1.
    eps = pyrucast.element_field.deformation(u, fes)
    assert abs(eps[0].value(0, 0, "eps_xx") - 1.0) < 1e-12
    # A field on another Coords shares the node numbers, not the nodes: the
    # cells would read the wrong displacements.
    other = pyrucast.Coords(2)
    x, y, z = (
        other.add_node([0.0, 0.0]),
        other.add_node([1.0, 0.0]),
        other.add_node([0.0, 1.0]),
    )
    u_b = pyrucast.NodeField(
        pyrucast.mesh.poi1_from_nodes([x, y, z]),
        ["u_x", "u_y"],
        values=[[0.0, 0.0], [1.0, 0.0], [0.0, 0.5]],
    )
    _refused(lambda: pyrucast.element_field.deformation(u_b, fes))


def test_strain_refuses_a_solution_on_another_coords():
    c = pyrucast.Coords(1)
    n0, n1 = c.add_node([0.0]), c.add_node([2.0])
    mesh = pyrucast.Mesh(c, "SEG2")
    mesh.unit().add_cell([n0, n1])
    fes = pyrucast.FiniteElementSpace(mesh)
    heat = pyrucast.model.heat_conduction(fes)
    material = pyrucast.element_field.material_field(heat, [("k", 2.0)])
    sol = pyrucast.NodeField(
        pyrucast.mesh.poi1_from_nodes([n0, n1]), ["T"], values=[[0.0], [4.0]]
    )
    # The solution's own Coords: the strain reads its gradient, 4 over 2.
    strain = pyrucast.element_field.strain(heat, sol, material)
    assert abs(strain[0].value(0, 0, "grad_T_x") - 2.0) < 1e-12
    # A solution on another Coords shares the node numbers, not the nodes:
    # the laws would read the wrong temperatures.
    other = pyrucast.Coords(1)
    sol_b = pyrucast.NodeField(
        pyrucast.mesh.poi1_from_nodes([other.add_node([0.0]), other.add_node([2.0])]),
        ["T"],
        values=[[0.0], [4.0]],
    )
    _refused(lambda: pyrucast.element_field.strain(heat, sol_b, material))
