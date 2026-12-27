"""Analytic cases of the heat step-by-step (``pyrucast.stepping``).

The transient schemes are checked on a problem with a single free
temperature, where each scheme is a scalar recurrence written out in the test
from the assembled capacity and conductance; the steady ones against their
closed-form profiles.
"""

import itertools
import math

import pyrucast as pc
import pytest

SIGMA_SB = 5.670374419e-8


def _rod(n_cells=2, length=2.0):
    """A 1-D rod of SEG2 on [0, length]: (mesh, fes, nodes)."""
    c = pc.Coords(1)
    nodes = [c.add_node([length * i / n_cells]) for i in range(n_cells + 1)]
    mesh = pc.Mesh(c, "SEG2")
    for a, b in itertools.pairwise(nodes):
        mesh.unit().add_cell([a, b])
    return mesh, pc.FiniteElementSpace(mesh), nodes


def _held(target, nodes, variable):
    held = pc.model.dirichlet(pc.mesh.poi1_from_nodes(nodes), target, variable)
    return held, held.multiplier_mesh()


def _entry(matrix, mesh, node):
    """The diagonal entry of a nodal matrix at ``node``: the product with the
    unit field at that node, read back there."""
    unit = pc.NodeField(pc.mesh.poi1_from_nodes([node]), [("T", 1.0)])
    return (matrix * unit).value(node, "q")


def _single_dof(scheme, theta=1.0, after_step=None):
    """A rod held at T = 0 at both ends, its middle at T = 1: one free
    temperature. Returns the run and the scalars ``c`` (capacity) and ``k``
    (conductance) of that temperature, with the materials of the start."""
    mesh, fes, nodes = _rod()
    conduction = pc.model.heat_conduction(fes)
    ends, _ = _held(conduction, [nodes[0], nodes[-1]], "T")
    model = conduction | ends
    materials = pc.element_field.material_field(
        conduction, [("k", 3.0), ("rho", 2.0), ("cp", 5.0)]
    )
    start = pc.NodeField(mesh, ["T"], values=[0.0, 1.0, 0.0])
    data = {
        "model": model,
        "times": [0.1 * k for k in range(6)],
        "materials": materials,
        "initial": {"temperature": start},
        "heat_scheme": scheme,
        "theta": theta,
        "hooks": {"after_step": after_step} if after_step else {},
    }
    pc.stepping.step_by_step(data)
    k = _entry(pc.matrix.stiffness(conduction, materials), mesh, nodes[1])
    c = _entry(pc.matrix.mass(conduction, materials), mesh, nodes[1])
    middle = [r["temperature"].value(nodes[1], "T") for r in data["results"]]
    return middle, c, k


@pytest.mark.parametrize("scheme", ["nonlinear", "linear"])
@pytest.mark.parametrize("theta", [1.0, 0.5])
def test_the_theta_scheme_is_its_recurrence(scheme, theta):
    """(c/Δt + θk) Tₙ₊₁ = (c/Δt − (1−θ)k) Tₙ for the free temperature."""
    middle, c, k = _single_dof(scheme, theta)
    dt = 0.1
    expected = [1.0]
    for _ in range(5):
        expected.append(
            expected[-1] * (c / dt - (1.0 - theta) * k) / (c / dt + theta * k)
        )
    for got, want in zip(middle, expected, strict=True):
        assert got == pytest.approx(want, rel=1e-9, abs=1e-12)


@pytest.mark.parametrize("theta", [1.0, 0.5])
def test_a_capacity_law_is_read_within_the_step(theta):
    # One insulated cell, rho = 1 and cp(T) = 1 + T, receives a heat of 2 in one
    # step from T = 0: (1 + θT) T = 2, the capacity read at T_θ = θT.
    coords = pc.Coords(2)
    line = pc.mesh.line(coords.add_node([0.0, 0.0]), coords.add_node([1.0, 0.0]), 1)
    cell = pc.mesh.extrude(line, [0.0, 1.0], 1)
    fes = pc.FiniteElementSpace(cell)
    heat = pc.model.heat_conduction(fes)
    source = pc.model.flux(fes, heat, "q")
    data = {
        "model": heat,
        "times": [0.0, 1.0],
        "materials": pc.element_field.material_field(heat, [("k", 1.0), ("rho", 1.0)]),
        "material_laws": pc.Evolution(
            [(0.0, 1.0), (10.0, 11.0)],
            abscissa_type="T",
            ordinate_type="cp",
            support=fes,
        ),
        "loads": pc.node_field.external_forces(
            source, pc.element_field.material_field(source, [("phi_q", 2.0)])
        ),
        "initial": {"temperature": pc.NodeField(cell, ["T"])},
        "heat_scheme": "nonlinear",
        "theta": theta,
        "precision": 1e-10,
    }
    pc.stepping.step_by_step(data)
    exact = (math.sqrt(1.0 + 8.0 * theta) - 1.0) / (2.0 * theta)
    reached = data["results"][-1]["temperature"]
    assert reached.min("T") == pytest.approx(exact, rel=1e-9)
    assert reached.max("T") == pytest.approx(exact, rel=1e-9)


def test_the_flux_kept_is_that_of_the_end_of_the_step():
    # k(T) = 1 + T and theta = 1/2: the step is solved with k at mid-step, the
    # flux it keeps is k(T) grad T at the temperature reached.
    coords = pc.Coords(2)
    line = pc.mesh.line(coords.add_node([0.0, 0.0]), coords.add_node([0.0, 1.0]), 1)
    cell = pc.mesh.extrude(line, [1.0, 0.0], 1)
    right = pc.mesh.points_on_plane(cell, [1.0, 0.0], [1.0, 0.0])
    fes = pc.FiniteElementSpace(cell)
    heat = pc.model.heat_conduction(fes)
    kept = []
    data = {
        "model": heat | pc.model.dirichlet(pc.mesh.to_poi1(line), heat, "T"),
        "times": [0.0, 1.0],
        "materials": pc.element_field.material_field(heat, [("rho", 1.0), ("cp", 1.0)]),
        "material_laws": pc.Evolution(
            [(0.0, 1.0), (10.0, 11.0)],
            abscissa_type="T",
            ordinate_type="k",
            support=fes,
        ),
        "loads": pc.NodeField(right, ["q"]) + 0.5,
        "initial": {"temperature": pc.NodeField(cell, ["T"])},
        "heat_scheme": "nonlinear",
        "theta": 0.5,
        "precision": 1e-10,
        "hooks": {"after_step": lambda data, state: kept.append(state.heat_behaviour)},
    }
    pc.stepping.step_by_step(data)
    temperature = data["results"][-1]["temperature"]["T"]
    slope = pc.element_field.gradient(temperature, fes)
    at_gauss = pc.element_field.interp_to_gauss(temperature, fes)
    for g in range(slope[0].gauss_count):
        expected = (1.0 + at_gauss[0].value(0, g, "T")) * slope[0].value(
            0, g, "grad_T_x"
        )
        assert kept[-1][0].value(0, g, "flux_x") == pytest.approx(expected, rel=1e-8)


def test_dupont_is_its_three_level_recurrence():
    """(c/Δt + (½+λ)k) T₂ = (c/Δt + (2λ−½)k) T₁ − λk T₀, from the second step on —
    with the true previous temperature, step after step."""
    middle, c, k = _single_dof("dupont")
    dt, lam = 0.1, 0.25
    # The first step has no previous one: it is the θ-scheme (θ = 1).
    expected = [1.0, c / dt / (c / dt + k)]
    for _ in range(4):
        t1, t0 = expected[-1], expected[-2]
        expected.append(
            ((c / dt + (2.0 * lam - 0.5) * k) * t1 - lam * k * t0)
            / (c / dt + (0.5 + lam) * k)
        )
    for got, want in zip(middle, expected, strict=True):
        assert got == pytest.approx(want, rel=1e-9, abs=1e-12)


def test_dupont_keeps_its_three_levels_when_a_hook_changes_the_materials():
    """The conductivity doubles after the second step: the recurrence goes on
    with 2k, still from the two temperatures before."""

    def double(data, state):
        if state.time > 0.15:
            materials = [("k", 6.0), ("rho", 2.0), ("cp", 5.0)]
            return {
                "materials": pc.element_field.material_field(data["model"], materials)
            }

    middle, c, k = _single_dof("dupont", after_step=double)
    dt, lam = 0.1, 0.25
    expected = [1.0, c / dt / (c / dt + k)]
    for factor in (1.0, 2.0, 2.0, 2.0):
        t1, t0 = expected[-1], expected[-2]
        now = factor * k
        expected.append(
            ((c / dt + (2.0 * lam - 0.5) * now) * t1 - lam * now * t0)
            / (c / dt + (0.5 + lam) * now)
        )
    assert middle == pytest.approx(expected, rel=1e-9, abs=1e-12)


def _plate():
    """A 4×1 QUA4 strip on [0, 2]×[0, 0.5]: (mesh, fes, node(i, j))."""
    c = pc.Coords(2)
    grid = [c.add_node([0.5 * i, 0.5 * j]) for j in range(2) for i in range(5)]

    def node(i, j):
        return grid[j * 5 + i]

    mesh = pc.Mesh(c, "QUA4")
    for i in range(4):
        mesh.unit().add_cell([node(i, 0), node(i + 1, 0), node(i + 1, 1), node(i, 1)])
    return c, mesh, pc.FiniteElementSpace(mesh), node


def test_steady_conduction_between_two_temperatures_is_linear():
    _, _, fes, node = _plate()
    conduction = pc.model.heat_conduction(fes)
    left, left_support = _held2(conduction, [node(0, 0), node(0, 1)])
    right, right_support = _held2(conduction, [node(4, 0), node(4, 1)])
    loads = _value(left_support, 20.0) | _value(right_support, 120.0)
    data = {
        "model": conduction | left | right,
        "times": [0.0, 1.0],
        "materials": pc.element_field.material_field(conduction, [("k", 2.0)]),
        "loads": loads,
    }
    pc.stepping.step_by_step(data)
    temperature = data["results"][-1]["temperature"]
    for i in range(5):
        for j in range(2):
            assert temperature.value(node(i, j), "T") == pytest.approx(20.0 + 25.0 * i)


def _held2(target, nodes):
    held = pc.model.dirichlet(pc.mesh.poi1_from_nodes(nodes), target, "T")
    return held, held.multiplier_mesh()


def _value(support, value):
    return pc.NodeField(support, [("imposed", value)])


def test_steady_radiation_balances_the_conducted_flux():
    """T(0) imposed, the far end radiating to T∞: the profile is linear and
    its end temperature solves k (T₀ − T_L)/L = σε (T_L⁴ − T∞⁴) — solved here by
    a scalar Newton, independent of the finite elements."""
    k, emis, t0, t_inf, length = 5.0, 0.8, 900.0, 300.0, 2.0
    c, mesh, fes, node = _plate()
    conduction = pc.model.heat_conduction(fes)
    edge = pc.Mesh(c, "SEG2")
    edge.unit().add_cell([node(4, 0), node(4, 1)])
    radiation = pc.model.radiation(pc.FiniteElementSpace(edge), conduction)
    left, left_support = _held2(conduction, [node(0, 0), node(0, 1)])
    model = conduction | radiation | left
    materials = pc.element_field.material_field_per_sub_model(
        model, [[("k", k)], [("emis", emis), ("T_inf", t_inf)], []]
    )
    data = {
        "model": model,
        "times": [0.0, 1.0],
        "materials": materials,
        "loads": _value(left_support, t0),
        "initial": {"temperature": _uniform(mesh, t0)},
        "precision": 1e-8,
    }
    pc.stepping.step_by_step(data)
    end = t0
    for _ in range(50):
        f = k * (t0 - end) / length - SIGMA_SB * emis * (end**4 - t_inf**4)
        df = -k / length - 4.0 * SIGMA_SB * emis * end**3
        end -= f / df
    temperature = data["results"][-1]["temperature"]
    assert data["results"][-1]["converged"]
    for j in range(2):
        assert temperature.value(node(4, j), "T") == pytest.approx(end, rel=1e-7)
        assert temperature.value(node(2, j), "T") == pytest.approx(
            0.5 * (t0 + end), rel=1e-7
        )


def _uniform(mesh, value):
    return pc.NodeField(mesh, [("T", value)])


def test_a_chained_relation_is_solved_with_its_multipliers():
    """A rod held at ``T(0) = 0`` and bound by ``T(L) − T(0) = 1``: that
    relation's master is the clamp's slave, a chain the elimination does not
    express. The steady profile is the linear one, ``T = x / L``."""
    _, fes, nodes = _rod()
    conduction = pc.model.heat_conduction(fes)
    clamp = pc.model.dirichlet(pc.mesh.poi1_from_nodes([nodes[0]]), conduction, "T")
    first, last = (pc.mesh.poi1_from_nodes([n]) for n in (nodes[0], nodes[-1]))
    link = pc.model.mpc([(last, "T", 1.0), (first, "T", -1.0)], conduction)
    model = conduction | clamp | link
    rhs = clamp.constraint_rhs([(nodes[0], 0.0)]) | link.constraint_rhs(
        [(nodes[-1], 1.0)]
    )
    k = pc.matrix.stiffness(model, pc.element_field.material_field(model, [("k", 1.0)]))
    # The fixture is what it claims: out of the elimination's scope.
    with pytest.raises(RuntimeError, match="chaining"):
        pc.solver.solve(k, rhs, relations="eliminate", cache=False)

    data = {
        "model": model,
        "times": [0.0, 1.0],
        "materials": pc.element_field.material_field(model, [("k", 1.0)]),
        "loads": rhs,
    }
    pc.stepping.step_by_step(data)
    temperature = data["results"][-1]["temperature"]
    for i, node in enumerate(nodes):
        assert temperature.value(node, "T") == pytest.approx(i / (len(nodes) - 1))


def test_a_heat_capacity_law_makes_the_heat_transient():
    # `cp` given by a law alone, absent from the constants, makes the heat
    # transient as the constant does: a constant law gives the constant's
    # temperatures.
    def middle(materials_of, laws):
        mesh, fes, nodes = _rod()
        conduction = pc.model.heat_conduction(fes)
        ends, _ = _held(conduction, [nodes[0], nodes[-1]], "T")
        start = pc.NodeField(mesh, ["T"], values=[0.0, 1.0, 0.0])
        data = {
            "model": conduction | ends,
            "times": [0.1 * k for k in range(4)],
            "materials": materials_of(conduction),
            "initial": {"temperature": start},
        }
        if laws is not None:
            data["material_laws"] = laws
        pc.stepping.step_by_step(data)
        return [r["temperature"].value(nodes[1], "T") for r in data["results"]]

    constant = middle(
        lambda m: pc.element_field.material_field(
            m, [("k", 3.0), ("rho", 2.0), ("cp", 5.0)]
        ),
        None,
    )
    by_law = middle(
        lambda m: pc.element_field.material_field(m, [("k", 3.0), ("rho", 2.0)]),
        pc.Evolution(
            [(0.0, 5.0), (1.0, 5.0)],
            abscissa_type="T",
            ordinate_type="cp",
            out_of_range="clamp",
        ),
    )
    assert 0.0 < constant[1] < 1.0  # transient: the middle cools, not at once
    assert by_law == pytest.approx(constant, rel=1e-12)


@pytest.mark.parametrize("scheme", ["nonlinear", "linear"])
def test_the_thermal_reactions_balance_the_injected_power(scheme):
    """A steady rod fed by a uniform source and held at T = 0 at both ends:
    the reactions at the imposed temperatures balance the injected power —
    their sum is its opposite, the reaction being ``−Cᵀλ`` as the mechanical
    one is. The power is measured on the source alone, not off the
    reactions."""
    length, k, phi = 2.0, 3.0, 5.0
    _, fes, nodes = _rod(4, length)
    conduction = pc.model.heat_conduction(fes)
    source = pc.model.flux(fes, conduction, "q")
    ends, _ = _held(conduction, [nodes[0], nodes[-1]], "T")
    model = conduction | source | ends
    materials = pc.element_field.material_field_per_sub_model(
        model, [[("k", k)], [("phi_q", phi)], []]
    )
    injected = pc.node_field.external_forces(source, materials).sum("q")
    data = {
        "model": model,
        "times": [0.0, 1.0],
        "materials": materials,
        "heat_scheme": scheme,
    }
    pc.stepping.step_by_step(data)
    reactions = data["results"][-1]["reactions"]
    assert reactions is not None
    assert "q" in reactions.components()
    assert reactions.sum("q") == pytest.approx(-injected, rel=1e-9)


def test_a_coupled_problem_keeps_the_mechanical_and_thermal_reactions():
    """A thermo-mechanical problem: one ``reactions`` field holds the
    mechanical forces and the thermal flux together. The mechanical part
    balances the force pulled along x at the right edge, the thermal one the
    injected power."""
    c = pc.Coords(2)
    grid = [c.add_node([0.5 * i, 0.5 * j]) for j in range(2) for i in range(3)]

    def node(i, j):
        return grid[j * 3 + i]

    mesh = pc.Mesh(c, "QUA4")
    for i in range(2):
        mesh.unit().add_cell([node(i, 0), node(i + 1, 0), node(i + 1, 1), node(i, 1)])
    fes = pc.FiniteElementSpace(mesh)
    conduction = pc.model.heat_conduction(fes)
    solid = pc.model.elasticity(fes, "plane_stress")
    source = pc.model.flux(fes, conduction, "q")
    left = [node(0, 0), node(0, 1)]
    heat_hold, _ = _held(conduction, left, "T")
    x_hold, _ = _held(solid, left, "u_x")
    y_hold, _ = _held(solid, [node(0, 0)], "u_y")  # no rigid translation in y
    model = conduction | solid | source | heat_hold | x_hold | y_hold
    materials = pc.element_field.material_field_per_sub_model(
        model,
        [[("k", 1.0)], [("E", 1.0), ("nu", 0.3)], [("phi_q", 2.0)], [], [], []],
    )
    each = 0.5
    end = pc.mesh.poi1_from_nodes([node(2, 0), node(2, 1)])
    pull = pc.NodeField(end, [("f_x", each)])
    injected = pc.node_field.external_forces(source, materials).sum("q")
    data = {
        "model": model,
        "times": [0.0, 1.0],
        "materials": materials,
        "loads": pull,
    }
    pc.stepping.step_by_step(data)
    reactions = data["results"][-1]["reactions"]
    components = reactions.components()
    assert "f_x" in components  # the mechanical reaction is kept
    assert "q" in components  # and the thermal one
    assert reactions.sum("f_x") == pytest.approx(-2 * each, rel=1e-9)
    assert reactions.sum("q") == pytest.approx(-injected, rel=1e-9)


def test_the_dupont_scheme_records_the_reactions():
    """Dupont's three-level scheme records the thermal reactions too, and
    every step obeys the energy balance: the injected power splits between
    what the capacity stores and what the supports take out, so
    ``reactions.sum("q")`` is the stored rate less the injected power. The
    first step, where the scheme falls back on the θ-scheme, and the Dupont
    ones alike."""
    length, k, phi = 2.0, 3.0, 5.0
    _, fes, nodes = _rod(4, length)
    conduction = pc.model.heat_conduction(fes)
    source = pc.model.flux(fes, conduction, "q")
    ends, _ = _held(conduction, [nodes[0], nodes[-1]], "T")
    model = conduction | source | ends
    materials = pc.element_field.material_field_per_sub_model(
        model, [[("k", k), ("rho", 1.0), ("cp", 2.0)], [("phi_q", phi)], []]
    )
    mass = pc.matrix.mass(conduction, materials)
    injected = pc.node_field.external_forces(source, materials).sum("q")
    data = {
        "model": model,
        "times": [0.1 * n for n in range(1, 5)],
        "materials": materials,
        "heat_scheme": "dupont",
    }
    pc.stepping.step_by_step(data)
    records = data["results"]
    for before, after in itertools.pairwise(records):
        dt = after["time"] - before["time"]
        stored = (mass * (after["temperature"] - before["temperature"])).sum("q") / dt
        assert after["reactions"].sum("q") == pytest.approx(
            stored - injected, rel=1e-9, abs=1e-12
        )


def test_a_heat_step_that_diverges_says_so_or_is_taken_shorter():
    """A square held at T = 0 on one side, fed by q = 10 on the other, whose
    conductivity 1 + T doubles from 0 to 1: at the balance T (1 + T/2) = q.
    From the conductivity of the start, the iterations of a single step
    diverge. Shorter steps land on the balance, and the mechanics is only
    solved at the temperatures the heat converged to."""
    c = pc.Coords(2)
    corners = ([0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0])
    nodes = [c.add_node(p) for p in corners]
    mesh = pc.Mesh(c, "QUA4")
    mesh.unit().add_cell(nodes)
    fes = pc.FiniteElementSpace(mesh)
    conduction = pc.model.heat_conduction(fes)
    solid = pc.model.elasticity(fes, "plane_stress")
    left = [nodes[0], nodes[3]]
    model = conduction | solid | _held(conduction, left, "T")[0]
    model = model | _held(solid, left, "u_x")[0] | _held(solid, nodes[:1], "u_y")[0]
    flux = pc.NodeField(pc.mesh.poi1_from_nodes(nodes[1:3]), [("q", 5.0)])
    heats, mechanics = [], []

    def run(**options):
        data = {
            "model": model,
            "times": [0.0, 1.0],
            "materials": pc.element_field.material_field(
                conduction | solid,
                [("k", 1.0), ("E", 1.0), ("nu", 0.0), ("alpha", 1e-3)],
            ),
            "material_laws": pc.Evolution(
                [(0.0, 1.0), (1.0, 2.0)],
                abscissa_type="T",
                ordinate_type="k",
                out_of_range="extrapolate",
            ),
            "loads": pc.Evolution([(0.0, flux * 0.0), (1.0, flux)], abscissa_type="t"),
            "hooks": {
                "after_heat": lambda data, state, heat: heats.append(heat.converged),
                "after_mechanics": lambda data, state, out: mechanics.append(out),
            },
            **options,
        }
        pc.stepping.step_by_step(data)
        return data["results"][-1]["temperature"].value(nodes[1], "T")

    with pytest.raises(RuntimeError, match="diverge.*adaptive_step"):
        run()
    assert (heats, mechanics) == ([False], [])

    assert run(adaptive_step=True) == pytest.approx(math.sqrt(21.0) - 1.0, rel=1e-6)
    assert not all(heats[1:]) and len(mechanics) == sum(heats)

    # What a hook changes in a step that is replayed is forgotten with it.
    def spoil(data, state, heat):
        return None if heat.converged else {"loads": flux * 100.0}

    assert run(adaptive_step=True, hooks={"after_heat": spoil}) == pytest.approx(
        math.sqrt(21.0) - 1.0, rel=1e-6
    )

    # The whole flux at once: no step is short enough, and the computation
    # says so, here from an instant that is not among ``times``.
    def bounded(data, state, heat):
        heats.append(heat.converged)
        assert len(heats) < 100

    heats.clear()
    with pytest.raises(RuntimeError, match="step exhausted"):
        run(
            adaptive_step=True,
            loads=flux,
            initial={"time": 0.0},
            times=[1.0, 2.0],
            hooks={"after_heat": bounded},
        )


@pytest.mark.parametrize("call", [1, 2])
def test_the_heat_solves_again_what_its_hook_has_changed(call):
    """A steady rod held at T = 0 at one end and at T = 1 at the other, where
    ``after_heat`` imposes T = 2 at its first or second call: with ``coherence``
    the step is not over before the heat has solved it too, even when the
    second pass has just agreed with the first."""
    _mesh, fes, nodes = _rod()
    conduction = pc.model.heat_conduction(fes)
    cold, _ = _held(conduction, [nodes[0]], "T")
    hot, support = _held(conduction, [nodes[-1]], "T")
    imposed = pc.NodeField(support, ["imposed"]) + 1.0
    twice = imposed * 2.0
    calls = []

    def double(data, state, heat):
        calls.append(heat)
        if len(calls) == call:
            return {"loads": twice}

    data = {
        "model": conduction | cold | hot,
        "times": [0.0, 1.0],
        "materials": pc.element_field.material_field(conduction, [("k", 3.0)]),
        "loads": imposed,
        "coherence": True,
        "hooks": {"after_heat": double},
    }
    pc.stepping.step_by_step(data)
    assert data["results"][-1]["temperature"].max("T") == pytest.approx(2.0, rel=1e-12)


def test_a_hook_adds_an_exchange_then_a_temperature():
    """A steady strip held at T = 0 at x = 0, insulated at x = L: T = 0
    everywhere. An exchange added at x = L brings that end to
    h T_ext / (h + k/L); a temperature imposed there, to its value."""
    _, mesh, fes, node = _plate()
    length, k, h, ambient = 2.0, 3.0, 0.5, 40.0
    conduction = pc.model.heat_conduction(fes)
    right = [node(4, 0), node(4, 1)]
    edge = pc.mesh.elements_on(pc.mesh.border(mesh), pc.mesh.poi1_from_nodes(right))
    exchange = pc.model.boundary_transfer(
        pc.FiniteElementSpace(edge), conduction, ["T"]
    )
    held, _ = _held(conduction, right, "T")
    insulated = conduction | _held(conduction, [node(0, 0), node(0, 1)], "T")[0]
    materials = pc.element_field.material_field(conduction, [("k", k)])
    film = pc.element_field.material_field(exchange, [("h_T", h), ("a_ext_T", ambient)])
    changes = {
        1.0: {"model": insulated | exchange, "materials": materials | film},
        2.0: {
            "model": insulated | exchange | held,
            "loads": pc.NodeField(held.multiplier_mesh(), ["imposed"]) + 7.0,
        },
    }
    data = {
        "model": insulated,
        "times": [0.0, 1.0, 2.0, 3.0],
        "materials": materials,
        "hooks": {"after_step": lambda data, state: changes.get(state.time)},
    }
    pc.stepping.step_by_step(data)
    end = [record["temperature"].value(right[0], "T") for record in data["results"]]
    assert end == pytest.approx(
        [0.0, 0.0, h * ambient / (h + k / length), 7.0], rel=1e-9, abs=1e-12
    )


@pytest.mark.parametrize("name", ["after_heat", "after_mechanics"])
def test_cells_taken_out_within_a_step(name):
    """Half of a heated strip is taken out during the first step. After the
    heat, the next step goes on from the temperature that heat gave, as a
    computation of the half resumed there; after the mechanics, a second
    coupling pass computes the step again, as if the half had been alone."""
    _, mesh, fes, node = _plate()
    left = [node(0, 0), node(0, 1)]

    def problem(space):
        conduction = pc.model.heat_conduction(space)
        solid = pc.model.elasticity(space, "plane_stress")
        hot, support = _held(conduction, left, "T")
        model = conduction | solid | hot | _held(solid, left, "u_x")[0]
        constants = {"k": 1.0, "rho": 1.0, "cp": 1.0, "E": 1.0, "nu": 0.3}
        return {
            "model": model | _held(solid, left[:1], "u_y")[0],
            "materials": pc.element_field.material_field(
                conduction | solid, list(constants.items())
            ),
            "loads": pc.NodeField(support, ["imposed"]) + 5.0,
        }

    near = [node(i, j) for i in range(3) for j in range(2)]
    half = problem(
        fes.restrict(pc.mesh.elements_on(mesh, pc.mesh.poi1_from_nodes(near)))
    )
    times = {"times": [0.0, 0.5, 1.0, 1.5]}
    cut = pc.stepping.step_by_step(
        {
            **problem(fes),
            **times,
            "coherence": name == "after_mechanics",
            "hooks": {name: lambda *_: half},
        }
    )["results"]
    start = {"initial": cut[1]} if name == "after_heat" else {}
    alone = pc.stepping.step_by_step({**half, **times, **start})["results"]
    for got, want in zip(cut[-2:], alone[-2:], strict=True):
        for n in near:
            assert got["temperature"].value(n, "T") == pytest.approx(
                want["temperature"].value(n, "T"), rel=1e-9
            )


def test_a_record_resumes_its_computation():
    """A transient heating and the expansion it causes, stopped at the third
    instant and resumed from its record with the whole list of times: the
    instants already computed are skipped, the others are those of a single
    computation."""
    _, _mesh, fes, node = _plate()
    conduction = pc.model.heat_conduction(fes)
    solid = pc.model.elasticity(fes, "plane_stress")
    left = [node(0, 0), node(0, 1)]
    hot, support = _held(conduction, left, "T")
    model = conduction | solid | hot | _held(solid, left, "u_x")[0]
    model = model | _held(solid, left[:1], "u_y")[0]
    constants = {"k": 1.0, "rho": 1.0, "cp": 1.0, "E": 1.0, "nu": 0.3, "alpha": 1e-3}
    data = {
        "model": model,
        "times": [0.0, 0.5, 1.0, 1.5, 2.0],
        "materials": pc.element_field.material_field(model, list(constants.items())),
        "loads": pc.NodeField(support, ["imposed"]) + 50.0,
    }
    whole = pc.stepping.step_by_step(dict(data))["results"]
    begun = pc.stepping.step_by_step({**data, "times": [0.0, 0.5, 1.0]})["results"]
    resumed = pc.stepping.step_by_step({**data, "initial": begun[-1]})["results"]
    assert [record["time"] for record in resumed] == [1.0, 1.5, 2.0]
    end = node(4, 1)
    for field, name in (("temperature", "T"), ("displacement", "u_x")):
        assert [record[field].value(end, name) for record in resumed] == pytest.approx(
            [record[field].value(end, name) for record in whole[2:]], rel=1e-12
        )
