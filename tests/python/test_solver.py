"""Python tests for `pyrucast.solver.solve` — dense LU end-to-end."""

import re

import pyrucast
import pytest


def test_poisson_1d_dirichlet_at_both_ends_recovers_linear_solution():
    """-u'' = 0 on [0, 1] with u(0) = 0, u(1) = 1. Analytical: u(x) = x.
    The Lagrange multipliers should match the boundary heat fluxes
    (+1 at the left, -1 at the right)."""
    n_elems = 4
    h = 1.0 / n_elems

    c = pyrucast.Coords(1)
    nodes = [c.add_node([i * h]) for i in range(n_elems + 1)]

    mesh = pyrucast.Mesh(c, "SEG2")
    for i in range(n_elems):
        mesh.unit().add_cell([nodes[i], nodes[i + 1]])
    fes = pyrucast.FiniteElementSpace(mesh)
    materials = pyrucast.ElementField(fes, ["k"])
    materials[0].set_uniform("k", 1.0)

    imposed_left = pyrucast.mesh.poi1_from_nodes([nodes[0]])
    imposed_right = pyrucast.mesh.poi1_from_nodes([nodes[-1]])
    conduction = pyrucast.model.heat_conduction(fes)
    left = pyrucast.model.dirichlet(imposed_left, conduction, "T")
    right = pyrucast.model.dirichlet(imposed_right, conduction, "T")
    mult_left = left.multiplier_mesh().node(0, 0, 0)
    mult_right = right.multiplier_mesh().node(0, 0, 0)
    model = pyrucast.model.heat_conduction(fes) | left | right

    # Load: imposed values at the multiplier nodes (slot "imposed").
    rhs_mesh = pyrucast.Mesh(c, "POI1")
    rhs_mesh.unit().add_cell([mult_left])
    rhs_mesh.unit().add_cell([mult_right])
    rhs = pyrucast.NodeField(rhs_mesh, ["imposed"])
    rhs[0].set_value(mult_left, "imposed", 0.0)
    rhs[0].set_value(mult_right, "imposed", 1.0)

    K = pyrucast.matrix.stiffness(model, materials)
    solution = pyrucast.solver.solve(K, rhs)

    tol = 1e-10
    # T(x_i) = x_i at every node.
    for i, node in enumerate(nodes):
        expected = i * h
        got = solution.value(node, "T")
        assert abs(got - expected) < tol, f"node {i}: got {got}, expected {expected}"
    # Boundary fluxes (Lagrange multipliers).
    assert abs(solution.value(mult_left, "lambda") - 1.0) < tol
    assert abs(solution.value(mult_right, "lambda") + 1.0) < tol


def test_solver_singular_matrix_errors():
    """Without any Dirichlet, the bare conduction matrix is singular
    (kernel = constants)."""
    c = pyrucast.Coords(1)
    a = c.add_node([0.0])
    b = c.add_node([1.0])
    mesh = pyrucast.Mesh(c, "SEG2")
    mesh.unit().add_cell([a, b])
    fes = pyrucast.FiniteElementSpace(mesh)
    materials = pyrucast.ElementField(fes, ["k"])
    materials[0].set_uniform("k", 1.0)

    model = pyrucast.model.heat_conduction(fes)
    K = pyrucast.matrix.stiffness(model, materials)

    rhs_mesh = pyrucast.Mesh(c, "POI1")
    rhs_mesh.unit().add_cell([a])
    rhs = pyrucast.NodeField(rhs_mesh, ["q"])

    try:
        pyrucast.solver.solve(K, rhs)
    except RuntimeError:
        pass
    else:
        raise AssertionError("expected RuntimeError for singular matrix")


def test_solver_with_nonzero_neumann():
    """Heat conduction with one Dirichlet at the left and a Neumann
    source at the right. Solution: u(x) = u_d + q * x / k.
    """
    n_elems = 2
    h = 1.0 / n_elems
    c = pyrucast.Coords(1)
    nodes = [c.add_node([i * h]) for i in range(n_elems + 1)]
    mesh = pyrucast.Mesh(c, "SEG2")
    for i in range(n_elems):
        mesh.unit().add_cell([nodes[i], nodes[i + 1]])
    fes = pyrucast.FiniteElementSpace(mesh)
    materials = pyrucast.ElementField(fes, ["k"])
    materials[0].set_uniform("k", 2.0)

    imposed_left = pyrucast.mesh.poi1_from_nodes([nodes[0]])
    conduction = pyrucast.model.heat_conduction(fes)
    left = pyrucast.model.dirichlet(imposed_left, conduction, "T")
    mult_left = left.multiplier_mesh().node(0, 0, 0)
    model = pyrucast.model.heat_conduction(fes) | left

    # Build a load NodeField with both components:
    #   "imposed" at mult_left → 5.0 (imposed value)
    #   "q"         at nodes[-1] → 1.0 (Neumann source on the boundary row)
    load_mesh = pyrucast.Mesh(c, "POI1")
    load_mesh.unit().add_cell([nodes[-1]])
    load_mesh.unit().add_cell([mult_left])
    rhs = pyrucast.NodeField(load_mesh, ["imposed", "q"])
    rhs[0].set_value(mult_left, "imposed", 5.0)
    rhs[0].set_value(nodes[-1], "q", 1.0)

    K = pyrucast.matrix.stiffness(model, materials)
    solution = pyrucast.solver.solve(K, rhs)

    # Expected linear solution: u(x) = 5 + 0.5 * x (because flux = 1, k = 2 → slope = 0.5).
    tol = 1e-10
    for i, node in enumerate(nodes):
        x = i * h
        expected = 5.0 + 0.5 * x
        got = solution.value(node, "T")
        assert abs(got - expected) < tol, f"node {i}: got {got}, expected {expected}"


def test_the_cache_answers_only_the_method_it_was_made_with():
    """A factorization kept by a solve is reused for the same `method` only:
    a Cholesky asked after an LU is attempted, not answered by the LU."""
    c = pyrucast.Coords(1)
    a = c.add_node([0.0])
    b = c.add_node([1.0])
    fes = pyrucast.FiniteElementSpace(pyrucast.mesh.line(a, b, 2))
    conduction = pyrucast.model.heat_conduction(fes)
    support = pyrucast.model.dirichlet(
        pyrucast.mesh.poi1_from_nodes([a]), conduction, "T"
    )
    model = conduction | support
    materials = pyrucast.element_field.material_field(model, [("k", 1.0)])
    k = pyrucast.matrix.stiffness(model, materials)
    rhs = support.constraint_rhs([(a, 1.0)])

    # Lagrange: the saddle-point admits no Cholesky, even after an LU.
    assert k.solve(rhs).value(b, "T") == pytest.approx(1.0)
    with pytest.raises(RuntimeError, match="positive definite"):
        k.solve(rhs, method="cholesky")
    # An LDLt takes it: symmetric is all it asks.
    assert k.solve(rhs, method="ldlt").value(b, "T") == pytest.approx(1.0)

    # Elimination: the reduced system admits one, after an LU as well.
    assert k.solve(rhs, relations="eliminate").value(b, "T") == pytest.approx(1.0)
    eliminated = k.solve(rhs, relations="eliminate", method="cholesky")
    assert eliminated.value(b, "T") == pytest.approx(1.0)


@pytest.mark.parametrize(
    ("method", "relations"),
    [("lu", "lagrange"), ("lu", "eliminate"), ("ldlt", "lagrange")],
)
def test_check_singular_names_an_unknown_of_the_part_nothing_holds(method, relations):
    """Two plates, only the first one clamped. Unchecked, the solve answers;
    checked, on the same matrix whose cache holds that first factorization, it
    refuses and names a node of the second plate."""
    c = pyrucast.Coords(2)
    plates = []
    for x in (0.0, 3.0):
        side = pyrucast.mesh.line(c.add_node([x, 0.0]), c.add_node([x + 1.0, 0.0]), 6)
        plates.append(pyrucast.mesh.extrude(side, [0.0, 1.0], 6))
    held, forgotten = plates
    elastic = pyrucast.model.elasticity(
        pyrucast.FiniteElementSpace(held | forgotten), "plane_strain"
    )
    edge = pyrucast.mesh.points_on_plane(held, [0.0, 0.0], [1.0, 0.0])
    model = elastic
    for component in ("u_x", "u_y"):
        model = model | pyrucast.model.dirichlet(edge, elastic, component)
    materials = pyrucast.element_field.material_field(model, [("E", 2e11), ("nu", 0.3)])
    k = pyrucast.matrix.stiffness(model, materials)
    corner = held.nearest_node([1.0, 1.0])
    load = pyrucast.NodeField(pyrucast.mesh.poi1_from_nodes([corner]), ["f_y"])
    load[0].set_value(corner, "f_y", 1.0)

    k.solve(load, method=method, relations=relations)
    with pytest.raises(RuntimeError, match="singular to rounding") as refusal:
        k.solve(load, method=method, relations=relations, check_singular=True)
    named = int(re.search(r"of node (\d+)", str(refusal.value)).group(1))
    # The second plate's nodes were created in one run, corner to corner.
    first, last = (forgotten.nearest_node(p).id for p in ([3.0, 0.0], [4.0, 1.0]))
    assert first <= named <= last


def test_check_singular_tells_a_hinged_beam_from_a_clamped_one():
    """A Cholesky takes both 200-cell cantilevers, hinged or clamped: the
    pivots of the hinged one, which turns freely, are not especially small. The
    check refuses it, and lets the clamped one through with its deflection
    P L³ / 3 E I."""
    length, young, inertia = 10.0, 2e11, 1e-6
    c = pyrucast.Coords(2)
    left, right = c.add_node([0.0, 0.0]), c.add_node([length, 0.0])
    line = pyrucast.mesh.line(left, right, 200)
    beam = pyrucast.model.bernoulli(
        pyrucast.FiniteElementSpace(line, interpolation="HERMITE3")
    )
    end = pyrucast.mesh.poi1_from_nodes([left])
    hinged = beam
    for component in ("u_x", "u_y"):
        hinged = hinged | pyrucast.model.dirichlet(end, beam, component)
    clamped = hinged | pyrucast.model.dirichlet(end, beam, "r_z")
    load = pyrucast.NodeField(pyrucast.mesh.poi1_from_nodes([right]), ["f_y"])
    load[0].set_value(right, "f_y", 1.0)

    def solve(model, check):
        materials = pyrucast.element_field.material_field(
            model, [("E", young), ("A", 1e-2), ("I", inertia)]
        )
        return pyrucast.matrix.stiffness(model, materials).solve(
            load, method="cholesky", relations="eliminate", check_singular=check
        )

    solve(hinged, False)
    with pytest.raises(RuntimeError, match="singular to rounding"):
        solve(hinged, True)
    deflection = solve(clamped, True).value(right, "u_y")
    assert deflection == pytest.approx(length**3 / (3 * young * inertia), rel=1e-6)


@pytest.mark.parametrize("relations", ["lagrange", "eliminate"])
def test_check_singular_bears_on_the_final_contact_status(relations):
    """A plate pushed onto a floor `u_y ≥ 0`. Held sideways, it is singular
    only once the floor lets go, and the check accepts it; free to slide, it is
    singular on the floor too, and the check refuses it. Without contact neither
    is held, so `"schur"` falls back on `"refactorize"`: one case stands for both."""
    c = pyrucast.Coords(2)
    side = pyrucast.mesh.line(c.add_node([0.0, 0.0]), c.add_node([1.0, 0.0]), 6)
    plate = pyrucast.mesh.extrude(side, [0.0, 1.0], 6)
    elastic = pyrucast.model.elasticity(
        pyrucast.FiniteElementSpace(plate), "plane_strain"
    )
    bottom = pyrucast.mesh.points_on_plane(plate, [0.0, 0.0], [0.0, 1.0])
    edge = pyrucast.mesh.points_on_plane(plate, [0.0, 0.0], [1.0, 0.0])
    sliding = elastic | pyrucast.model.dirichlet(bottom, elastic, "u_y", sense=">=")
    guided = sliding | pyrucast.model.dirichlet(edge, elastic, "u_x")
    top = plate.nearest_node([0.5, 1.0])
    load = pyrucast.NodeField(pyrucast.mesh.poi1_from_nodes([top]), ["f_y"])
    load[0].set_value(top, "f_y", -1e3)

    def solve(model):
        materials = pyrucast.element_field.material_field(
            model, [("E", 2e11), ("nu", 0.3)]
        )
        return pyrucast.matrix.stiffness(model, materials).solve(
            load, relations=relations, check_singular=True
        )

    assert solve(guided).value(top, "u_y") < 0.0
    with pytest.raises(RuntimeError, match="singular to rounding.*`u_x`"):
        solve(sliding)


def test_check_singular_refuses_a_repeated_contact():
    """A clamped plate pushed onto a floor `u_y ≥ 0` stated once, then twice.
    Without contact it is held either way; in contact, the second statement
    repeats the first and only their summed reaction is determined. This pair of
    methods is the one that answers without the check."""
    c = pyrucast.Coords(2)
    side = pyrucast.mesh.line(c.add_node([0.0, 0.0]), c.add_node([1.0, 0.0]), 4)
    plate = pyrucast.mesh.extrude(side, [0.0, 1.0], 4)
    elastic = pyrucast.model.elasticity(
        pyrucast.FiniteElementSpace(plate), "plane_strain"
    )
    clamp = pyrucast.mesh.points_on_plane(plate, [0.0, 0.0], [1.0, 0.0])
    right = pyrucast.mesh.points_on_plane(plate, [1.0, 0.0], [1.0, 0.0])
    once = elastic
    for component in ("u_x", "u_y"):
        once = once | pyrucast.model.dirichlet(clamp, elastic, component)
    once = once | pyrucast.model.dirichlet(right, elastic, "u_y", sense=">=")
    twice = once | pyrucast.model.dirichlet(right, elastic, "u_y", sense=">=")
    corner = plate.nearest_node([1.0, 1.0])
    load = pyrucast.NodeField(pyrucast.mesh.poi1_from_nodes([corner]), ["f_y"])
    load[0].set_value(corner, "f_y", -1e3)

    def solve(model):
        materials = pyrucast.element_field.material_field(
            model, [("E", 2e11), ("nu", 0.3)]
        )
        return pyrucast.matrix.stiffness(model, materials).solve(
            load, relations="eliminate", active_set="schur", check_singular=True
        )

    assert solve(once).value(corner, "u_y") == pytest.approx(0.0, abs=1e-12)
    with pytest.raises(RuntimeError, match="singular"):
        solve(twice)


@pytest.mark.parametrize(
    ("conductivity", "heat_in"), [(1e20, -1.0), (1e-17, 1.0)], ids=["stiff", "soft"]
)
def test_check_singular_accepts_a_contact_whatever_the_units(conductivity, heat_in):
    """A bar held at one end, with a stop `T ≥ 0` at the other. Pulled onto it,
    of conductivity 1e20, or pushed off it, of conductivity 1e-17: the
    coefficient 1 of the stop is tiny or huge next to the bar, and the system
    regular all the same. The multipliers are balanced before the check: only the
    elimination leaves it the units."""
    c = pyrucast.Coords(1)
    left, right = c.add_node([0.0]), c.add_node([1.0])
    heat = pyrucast.model.heat_conduction(
        pyrucast.FiniteElementSpace(pyrucast.mesh.line(left, right, 3))
    )
    held = pyrucast.mesh.poi1_from_nodes([left])
    stop = pyrucast.mesh.poi1_from_nodes([right])
    model = heat | pyrucast.model.dirichlet(held, heat, "T")
    model = model | pyrucast.model.dirichlet(stop, heat, "T", sense=">=")
    k = pyrucast.matrix.stiffness(
        model, pyrucast.element_field.material_field(model, [("k", conductivity)])
    )
    load = pyrucast.NodeField(stop, ["q"])
    load[0].set_value(right, "q", heat_in)
    solution = k.solve(load, relations="eliminate", check_singular=True)
    if heat_in < 0.0:
        # The whole load goes into the stop, whose reaction is minus the multiplier.
        assert solution.min("lambda") == pytest.approx(-1.0)
    else:
        assert solution.value(right, "T") == pytest.approx(1.0 / conductivity)


def test_ldlt_solves_relations_on_unknowns_without_stiffness():
    """A horizontal bar of two trusses has no transverse stiffness: its `u_y`
    are held by relations only, and one more relation ties the end to them."""
    c = pyrucast.Coords(2)
    a, b, d = (c.add_node([x, 0.0]) for x in (0.0, 1.0, 2.0))
    bar = pyrucast.mesh.line(a, b, 1) | pyrucast.mesh.line(b, d, 1)
    truss = pyrucast.model.truss(pyrucast.FiniteElementSpace(bar))

    def point(node):
        return pyrucast.mesh.poi1_from_nodes([node])

    lift = pyrucast.model.dirichlet(point(b), truss, "u_y")
    ground = pyrucast.model.dirichlet(point(d), truss, "u_y")
    # u_x(d) = u_y(b) - u_y(d)
    tie = pyrucast.model.mpc(
        [(point(d), "u_x", 1.0), (point(b), "u_y", -1.0), (point(d), "u_y", 1.0)],
        truss,
    )
    model = truss | lift | ground | tie
    for component in ("u_x", "u_y"):
        model = model | pyrucast.model.dirichlet(point(a), truss, component)
    materials = pyrucast.element_field.material_field(model, [("E", 1.0), ("A", 1.0)])
    k = pyrucast.matrix.stiffness(model, materials)

    x = k.solve(lift.constraint_rhs([(b, 1.0)]), method="ldlt")

    # The end follows the lift: the bar stretches by 1 over a length of 2, and
    # the tie carries its tension of 1/2 to the two transverse supports.
    assert x.value(b, "u_x") == pytest.approx(0.5)
    assert x.value(d, "u_x") == pytest.approx(1.0)
    for relation, expected in ((tie, -0.5), (lift, -0.5), (ground, 0.5)):
        multiplier = relation.multiplier_mesh().node(0, 0, 0)
        assert x.value(multiplier, "lambda") == pytest.approx(expected)
