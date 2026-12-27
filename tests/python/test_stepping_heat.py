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


def _single_dof(scheme, **settings):
    """A rod held at T = 0 at both ends, its middle at T = 1: one free
    temperature. Returns the run and the scalars ``c`` (capacity) and ``k``
    (conductance) of that temperature."""
    mesh, fes, nodes = _rod()
    conduction = pc.model.heat_conduction(fes)
    ends = pc.model.dirichlet(
        pc.mesh.poi1_from_nodes([nodes[0], nodes[-1]]), conduction, "T"
    )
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
        **settings,
    }
    pc.stepping.step_by_step(data)
    # The start is 1 at the free node and 0 elsewhere: the product with it reads
    # the diagonal entry there.
    k = (pc.matrix.stiffness(conduction, materials) * start).value(nodes[1], "q")
    c = (pc.matrix.mass(conduction, materials) * start).value(nodes[1], "q")
    middle = [r["temperature"].value(nodes[1], "T") for r in data["results"]]
    return middle, c, k


@pytest.mark.parametrize("scheme", ["nonlinear", "linear"])
@pytest.mark.parametrize("theta", [1.0, 0.5])
def test_the_theta_scheme_is_its_recurrence(scheme, theta):
    """(c/Δt + θk) Tₙ₊₁ = (c/Δt − (1−θ)k) Tₙ for the free temperature."""
    middle, c, k = _single_dof(scheme, theta=theta)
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
    assert data["results"][-1]["reactions"] is None  # nothing holds the model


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


@pytest.mark.parametrize(
    "hooks",
    [{}, {"after_step": lambda data, _: {"materials": data["materials"] * 1.0}}],
)
def test_dupont_is_its_three_level_recurrence(hooks):
    """(c/Δt + (½+λ)k) T₂ = (c/Δt + (2λ−½)k) T₁ − λk T₀, from the second step on —
    with the true previous temperature, step after step, also when a hook puts
    another field of materials in place at each step."""
    middle, c, k = _single_dof("dupont", hooks=hooks)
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


def _plate():
    """A 4×1 QUA4 strip on [0, 2]×[0, 0.5]: (coords, mesh, fes, grid), the node
    of column ``i`` and row ``j`` being ``grid[i][j]``."""
    c = pc.Coords(2)
    grid = [[c.add_node([0.5 * i, 0.5 * j]) for j in range(2)] for i in range(5)]
    mesh = pc.Mesh(c, "QUA4")
    for left, right in itertools.pairwise(grid):
        mesh.unit().add_cell([left[0], right[0], right[1], left[1]])
    return c, mesh, pc.FiniteElementSpace(mesh), grid


def test_steady_conduction_between_two_temperatures_is_linear():
    _, _, fes, grid = _plate()
    conduction = pc.model.heat_conduction(fes)
    left = pc.model.dirichlet(pc.mesh.poi1_from_nodes(grid[0]), conduction, "T")
    right = pc.model.dirichlet(pc.mesh.poi1_from_nodes(grid[4]), conduction, "T")
    loads = pc.NodeField(left.multiplier_mesh(), [("imposed", 20.0)]) | pc.NodeField(
        right.multiplier_mesh(), [("imposed", 120.0)]
    )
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
            assert temperature.value(grid[i][j], "T") == pytest.approx(20.0 + 25.0 * i)


def test_steady_radiation_balances_the_conducted_flux():
    """T(0) imposed, the far end radiating to T∞: the profile is linear and
    its end temperature solves k (T₀ − T_L)/L = σε (T_L⁴ − T∞⁴) — solved here by
    a scalar Newton, independent of the finite elements."""
    k, emis, t0, t_inf, length = 5.0, 0.8, 900.0, 300.0, 2.0
    c, mesh, fes, grid = _plate()
    conduction = pc.model.heat_conduction(fes)
    edge = pc.Mesh(c, "SEG2")
    edge.unit().add_cell(grid[4])
    radiation = pc.model.radiation(pc.FiniteElementSpace(edge), conduction)
    left = pc.model.dirichlet(pc.mesh.poi1_from_nodes(grid[0]), conduction, "T")
    model = conduction | radiation | left
    materials = pc.element_field.material_field_per_sub_model(
        model, [[("k", k)], [("emis", emis), ("T_inf", t_inf)], []]
    )
    data = {
        "model": model,
        "times": [0.0, 1.0],
        "materials": materials,
        "loads": pc.NodeField(left.multiplier_mesh(), [("imposed", t0)]),
        "initial": {"temperature": pc.NodeField(mesh, [("T", t0)])},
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
        assert temperature.value(grid[4][j], "T") == pytest.approx(end, rel=1e-7)
        assert temperature.value(grid[2][j], "T") == pytest.approx(
            0.5 * (t0 + end), rel=1e-7
        )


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
    mesh, fes, nodes = _rod()
    conduction = pc.model.heat_conduction(fes)
    ends = pc.mesh.poi1_from_nodes([nodes[0], nodes[-1]])
    start = pc.NodeField(mesh, ["T"], values=[0.0, 1.0, 0.0])
    constants = [("k", 3.0), ("rho", 2.0), ("cp", 5.0)]
    data = {
        "model": conduction | pc.model.dirichlet(ends, conduction, "T"),
        "times": [0.1 * k for k in range(4)],
        "materials": pc.element_field.material_field(conduction, constants),
        "initial": {"temperature": start},
    }
    with_law = {
        **data,
        "materials": pc.element_field.material_field(conduction, constants[:2]),
        "material_laws": pc.Evolution(
            [(0.0, 5.0), (1.0, 5.0)],
            abscissa_type="T",
            ordinate_type="cp",
            out_of_range="clamp",
        ),
    }
    constant, by_law = (
        [
            record["temperature"].value(nodes[1], "T")
            for record in pc.stepping.step_by_step(given)["results"]
        ]
        for given in (data, with_law)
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
    ends = pc.model.dirichlet(
        pc.mesh.poi1_from_nodes([nodes[0], nodes[-1]]), conduction, "T"
    )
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
    grid = [[c.add_node([0.5 * i, 0.5 * j]) for j in range(2)] for i in range(3)]
    mesh = pc.Mesh(c, "QUA4")
    for near, far in itertools.pairwise(grid):
        mesh.unit().add_cell([near[0], far[0], far[1], near[1]])
    fes = pc.FiniteElementSpace(mesh)
    conduction = pc.model.heat_conduction(fes)
    solid = pc.model.elasticity(fes, "plane_stress")
    source = pc.model.flux(fes, conduction, "q")
    left = pc.mesh.poi1_from_nodes(grid[0])
    corner = pc.mesh.poi1_from_nodes(grid[0][:1])
    heat_hold = pc.model.dirichlet(left, conduction, "T")
    x_hold = pc.model.dirichlet(left, solid, "u_x")
    y_hold = pc.model.dirichlet(corner, solid, "u_y")  # no rigid translation in y
    model = conduction | solid | source | heat_hold | x_hold | y_hold
    materials = pc.element_field.material_field_per_sub_model(
        model,
        [[("k", 1.0)], [("E", 1.0), ("nu", 0.3)], [("phi_q", 2.0)], [], [], []],
    )
    each = 0.5
    pull = pc.NodeField(pc.mesh.poi1_from_nodes(grid[2]), [("f_x", each)])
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
    ends = pc.model.dirichlet(
        pc.mesh.poi1_from_nodes([nodes[0], nodes[-1]]), conduction, "T"
    )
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
    model = (
        conduction
        | solid
        | pc.model.dirichlet(pc.mesh.poi1_from_nodes(left), conduction, "T")
        | pc.model.dirichlet(pc.mesh.poi1_from_nodes(left), solid, "u_x")
        | pc.model.dirichlet(pc.mesh.poi1_from_nodes(nodes[:1]), solid, "u_y")
    )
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
    spoilt = {False: {"loads": flux * 100.0}, True: None}
    hooks = {"after_heat": lambda data, state, heat: spoilt[heat.converged]}
    assert run(adaptive_step=True, hooks=hooks) == pytest.approx(
        math.sqrt(21.0) - 1.0, rel=1e-6
    )

    # The whole flux at once: no step is short enough, and the computation
    # says so before a hundred attempts, here from an instant that is not among
    # ``times``.
    attempts = iter([None] * 100)
    with pytest.raises(RuntimeError, match="step exhausted"):
        run(
            adaptive_step=True,
            loads=flux,
            initial={"time": 0.0},
            times=[1.0, 2.0],
            hooks={"after_heat": lambda *_: next(attempts)},
        )


def test_the_heat_solves_again_what_its_hook_has_changed():
    """A steady rod held at T = 0 at one end and at T = 1 at the other, where
    ``after_heat`` imposes T = 2 at its second call: the second pass has just
    agreed with the first, and with ``coherence`` the step is not over before
    the heat has solved the change too."""
    _mesh, fes, nodes = _rod()
    conduction = pc.model.heat_conduction(fes)
    cold = pc.model.dirichlet(pc.mesh.poi1_from_nodes([nodes[0]]), conduction, "T")
    hot = pc.model.dirichlet(pc.mesh.poi1_from_nodes([nodes[-1]]), conduction, "T")
    changes = iter(
        [None, {"loads": pc.NodeField(hot.multiplier_mesh(), [("imposed", 2.0)])}]
    )
    data = {
        "model": conduction | cold | hot,
        "times": [0.0, 1.0],
        "materials": pc.element_field.material_field(conduction, [("k", 3.0)]),
        "loads": pc.NodeField(hot.multiplier_mesh(), [("imposed", 1.0)]),
        "coherence": True,
        "hooks": {"after_heat": lambda *_: next(changes, None)},
    }
    pc.stepping.step_by_step(data)
    assert data["results"][-1]["temperature"].max("T") == pytest.approx(2.0, rel=1e-12)


def test_a_hook_adds_an_exchange_then_a_temperature():
    """A steady strip held at T = 0 at x = 0, insulated at x = L: T = 0
    everywhere. An exchange added at x = L brings that end to
    h T_ext / (h + k/L); a temperature imposed there, to its value."""
    _, mesh, fes, grid = _plate()
    length, k, h, ambient = 2.0, 3.0, 0.5, 40.0
    conduction = pc.model.heat_conduction(fes)
    right = grid[4]
    edge = pc.mesh.elements_on(pc.mesh.border(mesh), pc.mesh.poi1_from_nodes(right))
    exchange = pc.model.boundary_transfer(
        pc.FiniteElementSpace(edge), conduction, ["T"]
    )
    held = pc.model.dirichlet(pc.mesh.poi1_from_nodes(right), conduction, "T")
    insulated = conduction | pc.model.dirichlet(
        pc.mesh.poi1_from_nodes(grid[0]), conduction, "T"
    )
    materials = pc.element_field.material_field(conduction, [("k", k)])
    film = pc.element_field.material_field(exchange, [("h_T", h), ("a_ext_T", ambient)])
    changes = {
        1.0: {"model": insulated | exchange, "materials": materials | film},
        2.0: {
            "model": insulated | exchange | held,
            "loads": pc.NodeField(held.multiplier_mesh(), [("imposed", 7.0)]),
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


@pytest.mark.parametrize("hook", ["after_heat", "after_mechanics"])
def test_cells_taken_out_within_a_step(hook):
    """Half of a heated strip is taken out during the first step. After the
    heat, the next step goes on from the temperature that heat gave, as a
    computation of the half resumed there; after the mechanics, a second
    coupling pass computes the step again, as if the half had been alone."""
    _, mesh, fes, grid = _plate()
    near = [*grid[0], *grid[1], *grid[2]]
    half = fes.restrict(pc.mesh.elements_on(mesh, pc.mesh.poi1_from_nodes(near)))
    whole_laws, half_laws = (
        pc.model.heat_conduction(space) | pc.model.elasticity(space, "plane_stress")
        for space in (fes, half)
    )
    hot = pc.model.dirichlet(pc.mesh.poi1_from_nodes(near[:2]), whole_laws, "T")
    supports = (
        hot
        | pc.model.dirichlet(pc.mesh.poi1_from_nodes(near[:2]), whole_laws, "u_x")
        | pc.model.dirichlet(pc.mesh.poi1_from_nodes(near[:1]), whole_laws, "u_y")
    )
    constants = {"k": 1.0, "rho": 1.0, "cp": 1.0, "E": 1.0, "nu": 0.3}
    materials = pc.element_field.material_field(whole_laws, list(constants.items()))
    halved = {"model": half_laws | supports, "materials": materials.restrict(half)}
    data = {
        "model": whole_laws | supports,
        "times": [0.0, 0.5, 1.0, 1.5],
        "materials": materials,
        "loads": pc.NodeField(hot.multiplier_mesh(), [("imposed", 5.0)]),
        "coherence": hook == "after_mechanics",
    }
    cut = pc.stepping.step_by_step({**data, "hooks": {hook: lambda *_: halved}})
    start = {"initial": cut["results"][1]} if hook == "after_heat" else {}
    alone = pc.stepping.step_by_step({**data, **halved, **start})
    for got, want in zip(cut["results"][-2:], alone["results"][-2:], strict=True):
        for n in near:
            assert got["temperature"].value(n, "T") == pytest.approx(
                want["temperature"].value(n, "T"), rel=1e-9
            )


def test_a_record_resumes_its_computation():
    """A transient heating and the expansion it causes, stopped at the third
    instant and resumed from its record with the whole list of times: the
    instants already computed are skipped, the others are those of a single
    computation."""
    _, _mesh, fes, grid = _plate()
    conduction = pc.model.heat_conduction(fes)
    solid = pc.model.elasticity(fes, "plane_stress")
    hot = pc.model.dirichlet(pc.mesh.poi1_from_nodes(grid[0]), conduction, "T")
    model = (
        conduction
        | solid
        | hot
        | pc.model.dirichlet(pc.mesh.poi1_from_nodes(grid[0]), solid, "u_x")
        | pc.model.dirichlet(pc.mesh.poi1_from_nodes(grid[0][:1]), solid, "u_y")
    )
    constants = {"k": 1.0, "rho": 1.0, "cp": 1.0, "E": 1.0, "nu": 0.3, "alpha": 1e-3}
    data = {
        "model": model,
        "times": [0.0, 0.5, 1.0, 1.5, 2.0],
        "materials": pc.element_field.material_field(model, list(constants.items())),
        "loads": pc.NodeField(hot.multiplier_mesh(), [("imposed", 50.0)]),
    }
    whole = pc.stepping.step_by_step(dict(data))["results"]
    begun = pc.stepping.step_by_step({**data, "times": [0.0, 0.5, 1.0]})["results"]
    resumed = pc.stepping.step_by_step({**data, "initial": begun[-1]})["results"]
    assert [record["time"] for record in resumed] == [1.0, 1.5, 2.0]
    end = grid[4][1]
    for field, name in (("temperature", "T"), ("displacement", "u_x")):
        assert [record[field].value(end, name) for record in resumed] == pytest.approx(
            [record[field].value(end, name) for record in whole[2:]], rel=1e-12
        )
