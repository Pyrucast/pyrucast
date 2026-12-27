"""Contact, load control, adaptive steps, coupling passes and hooks of the
step-by-step (``pyrucast.stepping``), each against a closed-form answer."""

import itertools

import pyrucast as pc
import pytest

E, NU = 1000.0, 0.25
NX, NY, L, H = 4, 2, 2.0, 1.0


def _strip():
    c = pc.Coords(2)
    grid = [
        c.add_node([i * L / NX, j * H / NY])
        for j in range(NY + 1)
        for i in range(NX + 1)
    ]

    def node(i, j):
        return grid[j * (NX + 1) + i]

    mesh = pc.Mesh(c, "QUA4")
    for j in range(NY):
        for i in range(NX):
            mesh.unit().add_cell(
                [node(i, j), node(i + 1, j), node(i + 1, j + 1), node(i, j + 1)]
            )
    return mesh, pc.FiniteElementSpace(mesh), node


def _fix(target, nodes, variable, sense="="):
    constraint = pc.model.dirichlet(
        pc.mesh.poi1_from_nodes(nodes), target, variable, sense
    )
    return constraint, constraint.multiplier_mesh()


def _edge_traction(nodes, component, total):
    """Nodal forces of a uniform traction of resultant ``total`` along an edge
    of equal segments: half a share at each end."""
    support = pc.mesh.poi1_from_nodes(nodes)
    share = total / (len(nodes) - 1)
    values = [0.5 * share] + [share] * (len(nodes) - 2) + [0.5 * share]
    return pc.NodeField(support, [component], values=values)


def _value(support, component, value):
    return pc.NodeField(support, [(component, value)])


def _hung_strip():
    """A strip hanging from its top edge (held in y, and in x at one corner),
    pulled down by a uniform traction on its bottom edge."""
    mesh, fes, node = _strip()
    solid = pc.model.elasticity(fes, "plane_stress")
    top = [node(i, NY) for i in range(NX + 1)]
    bottom = [node(i, 0) for i in range(NX + 1)]
    model = solid | _fix(solid, top, "u_y")[0] | _fix(solid, [node(0, NY)], "u_x")[0]
    materials = pc.element_field.material_field(model, [("E", E), ("nu", NU)])
    return mesh, node, solid, model, materials, bottom


def test_contact_stops_the_strip_on_the_floor():
    """Uniform tension σ = t stretches the strip by t H / E until its bottom
    meets the floor a gap g below; from then on the bottom stays at −g and
    the floor takes the rest, (t − E g / H)·L."""
    gap = 0.02
    _mesh, _node, solid, model, materials, bottom = _hung_strip()
    floor, floor_support = _fix(solid, bottom, "u_y", ">=")
    model = model | floor
    pull = _edge_traction(bottom, "f_y", -1.0 * L)
    floor_at = _value(floor_support, "imposed", -gap)
    data = {
        "model": model,
        "times": [0.0, 0.25, 0.5, 0.75, 1.0],
        "materials": materials,
        "loads": pc.Evolution(
            [(0.0, pull * 0.0 | floor_at), (1.0, pull * 40.0 | floor_at)],
            abscissa_type="t",
        ),
    }
    pc.stepping.step_by_step(data)
    for record in data["results"][1:]:
        traction = 40.0 * record["time"]
        free = -traction * H / E
        if free > -gap:
            expected, carried = free, 0.0
        else:
            expected, carried = -gap, (traction - E * gap / H) * L
        for n in bottom:
            assert record["displacement"].value(n, "u_y") == pytest.approx(
                expected, rel=1e-6
            )
        floor_force = sum(record["reactions"].value(n, "f_y") for n in bottom)
        assert floor_force == pytest.approx(carried, rel=1e-6, abs=1e-9)


def _pulled_strip():
    """A plane-stress strip held at x = 0 (in x) and y = 0 (in y), with a unit
    traction on its right edge: uniform uniaxial σ_xx."""
    mesh, fes, node = _strip()
    solid = pc.model.elasticity(fes, "plane_stress")
    left = [node(0, j) for j in range(NY + 1)]
    bottom = [node(i, 0) for i in range(NX + 1)]
    model = solid | _fix(solid, left, "u_x")[0] | _fix(solid, bottom, "u_y")[0]
    materials = pc.element_field.material_field(model, [("E", E), ("nu", NU)])
    right = [node(NX, j) for j in range(NY + 1)]
    return mesh, node, model, materials, _edge_traction(right, "f_x", H)


def test_automatic_control_cuts_a_large_step_and_lands_on_the_target():
    """A step straining 5e-3 under a control aiming at 1e-3 per step is cut
    into several; the target is reached all the same, with the linear
    answer u_x = σ x / E."""
    _mesh, node, model, materials, unit = _pulled_strip()
    data = {
        "model": model,
        "times": [0.0, 1.0],
        "materials": materials,
        "loads": pc.Evolution(
            [(0.0, unit * 0.0), (1.0, unit * 5.0)], abscissa_type="t"
        ),
        "automatic": True,
        "automatic_target": 1e-3,
        "save_times": [0.0, 0.2, 0.4, 0.6, 0.8, 1.0],
    }
    steps = []
    data["hooks"] = {"after_step": lambda d, s: steps.append(s.time)}
    pc.stepping.step_by_step(data)
    assert len(steps) >= 4
    assert steps[-1] == pytest.approx(1.0)
    last = data["results"][-1]
    assert last["time"] == pytest.approx(1.0)
    assert last["displacement"].value(node(NX, 1), "u_x") == pytest.approx(
        5.0 * L / E, rel=1e-6
    )


def test_indirect_control_advances_the_strain_by_the_target():
    """Under indirect control the pilot load grows so that each step adds
    Δτ to the strain along its own direction: the first step along
    (1, 1, 1) — ε_xx + ε_yy = (1 − ν) σ / E = Δτ —, the next ones along ε
    itself — ‖ε‖ grows by Δτ, ‖ε‖ = √(1 + ν²) σ / E."""
    _mesh, _node, model, materials, unit = _pulled_strip()
    target = 1e-3
    data = {
        "model": model,
        "times": [0.0, 1.0, 2.0, 3.0],
        "materials": materials,
        "indirect_control": {"load": unit, "increment": target},
    }
    pc.stepping.step_by_step(data)
    norm = (1.0 + NU**2) ** 0.5
    first = E * target / (1.0 - NU)
    expected = [0.0, first, first + E * target / norm, first + 2.0 * E * target / norm]
    for record, sigma in zip(data["results"], expected, strict=True):
        assert record["load_multiplier"] == pytest.approx(sigma, rel=1e-6)
        if record["behaviour"] is not None:
            assert record["behaviour"].max("sigma_xx") == pytest.approx(sigma, rel=1e-6)
    # Resumed from its second record, the multiplier goes on from the one reached.
    resumed = pc.stepping.step_by_step({**data, "initial": data["results"][1]})
    assert [record["load_multiplier"] for record in resumed["results"]] == (
        pytest.approx(expected[1:], rel=1e-6)
    )


def test_adaptive_steps_reach_the_targets_of_a_plastic_pull():
    """With adaptive steps the instants between two targets are the solver's
    choice; what is recorded at the targets is the plastic answer."""
    sigma_y = 2.0
    _mesh, fes, node = _strip()
    solid = pc.model.plasticity_perfect(fes, "plane_stress")
    left = [node(0, j) for j in range(NY + 1)]
    bottom = [node(i, 0) for i in range(NX + 1)]
    right = [node(NX, j) for j in range(NY + 1)]
    pull, support = _fix(solid, right, "u_x")
    model = solid | _fix(solid, left, "u_x")[0] | _fix(solid, bottom, "u_y")[0] | pull
    materials = pc.element_field.material_field(
        model, [("E", E), ("nu", NU), ("sigma_y", sigma_y)]
    )
    data = {
        "model": model,
        "times": [0.0, 1.0, 2.0],
        "materials": materials,
        "loads": pc.Evolution(
            [
                (0.0, _value(support, "imposed", 0.0)),
                (2.0, _value(support, "imposed", 8e-3 * L)),
            ],
            abscissa_type="t",
        ),
        "adaptive_step": True,
    }
    pc.stepping.step_by_step(data)
    assert [r["time"] for r in data["results"]] == [0.0, 1.0, 2.0]
    for record in data["results"][1:]:
        assert record["behaviour"].max("sigma_xx") == pytest.approx(sigma_y, rel=1e-4)
        assert record["behaviour"].max("p") == pytest.approx(
            4e-3 * record["time"] - sigma_y / E, rel=1e-3
        )


def test_hooks_see_every_step_and_may_add_a_load():
    """A load added by ``extra_mechanical_load`` acts like a given one; the
    after-step hook sees each step once."""
    _mesh, node, model, materials, unit = _pulled_strip()
    seen = []
    data = {
        "model": model,
        "times": [0.0, 1.0, 2.0],
        "materials": materials,
        "hooks": {
            "extra_mechanical_load": lambda d, s, t: unit * t,
            "after_step": lambda d, s: seen.append(s.time),
        },
    }
    pc.stepping.step_by_step(data)
    assert seen == [1.0, 2.0]
    assert data["results"][-1]["displacement"].value(
        node(NX, 0), "u_x"
    ) == pytest.approx(2.0 * L / E, rel=1e-9)


@pytest.mark.parametrize(
    "name, coherence, displaced",
    [
        ("after_heat", False, [2.0, 2.0]),
        ("after_mechanics", False, [1.0, 2.0]),
        ("after_mechanics", True, [2.0, 2.0]),
        ("after_step", False, [1.0, 2.0]),
    ],
)
def test_a_change_serves_the_next_mechanics(name, coherence, displaced):
    """A hook doubles the load of a strip in tension during the first step: the
    mechanics that follows is the first to see it — in the same step after the
    heat, or after the mechanics with coupling passes. There the hook acts after
    the second pass, when the temperatures agree: one more pass is made."""
    _mesh, node, solid, _materials, unit = _pulled_strip()
    conduction = pc.model.heat_conduction(solid.fespace())
    held, _ = _fix(conduction, [node(0, 0)], "T")
    model = solid | conduction | held
    data = {
        "model": model,
        "times": [0.0, 1.0, 2.0],
        "materials": pc.element_field.material_field(
            model, [("E", E), ("nu", NU), ("k", 1.0)]
        ),
        "loads": unit,
        "coherence": coherence,
    }
    calls = []

    def double(*_):
        calls.append(name)
        if len(calls) > int(coherence):
            return {"loads": twice}

    twice = unit * 2.0
    data["hooks"] = {name: double}
    pc.stepping.step_by_step(data)
    end = node(NX, 0)
    assert [
        record["displacement"].value(end, "u_x") * E / L for record in data["results"]
    ] == pytest.approx([0.0, *displaced], rel=1e-9)


@pytest.mark.parametrize("resumed", [False, True])
def test_entries_may_cover_only_the_instants_to_come(resumed):
    """A strip in tension whose modulus, read from a variable, is given from
    t = 1 on, by a hook or to the computation resumed there: E, then E / 2."""
    _mesh, node, solid, materials, unit = _pulled_strip()
    softer = pc.Evolution(
        [
            (t, pc.ElementField(solid.fespace(), [("softening", s)]))
            for t, s in ((1.0, 0.0), (2.0, 1.0))
        ],
        abscissa_type="t",
    )
    law = pc.Evolution(
        [(0.0, E), (1.0, E / 2.0)], abscissa_type="softening", ordinate_type="E"
    )
    constant = pc.Evolution([(1.0, materials), (2.0, materials)], abscissa_type="t")
    late = {"materials": constant, "variables": softer, "material_laws": law}
    data = {"model": solid, "materials": materials, "loads": unit}
    if resumed:
        first = pc.stepping.step_by_step({**data, "times": [0.0, 1.0]})
        data |= {**late, "initial": first["results"][-1]}
    else:
        data["hooks"] = {
            "after_step": lambda data, state: late if state.time == 1.0 else None
        }
    data["times"] = [0.0, 1.0, 2.0]
    pc.stepping.step_by_step(data)
    end = node(NX, 0)
    assert [
        record["displacement"].value(end, "u_x") * E / L
        for record in data["results"][-2:]
    ] == pytest.approx([1.0, 2.0], rel=1e-9)


def test_a_changed_load_is_solved_again_without_a_thermal_model():
    """The same doubled load on the strip alone, with ``coherence``: there is no
    temperature to agree on, and still one more pass for the new load."""
    _mesh, node, solid, materials, unit = _pulled_strip()
    twice = unit * 2.0
    passes = []

    def double(data, state, mechanics):
        passes.append(state.time)
        return {"loads": twice}

    data = {
        "model": solid,
        "times": [0.0, 1.0, 2.0],
        "materials": materials,
        "loads": unit,
        "coherence": True,
        "hooks": {"after_mechanics": double},
    }
    pc.stepping.step_by_step(data)
    end = node(NX, 0)
    assert [
        record["displacement"].value(end, "u_x") * E / L for record in data["results"]
    ] == pytest.approx([0.0, 2.0, 2.0], rel=1e-9)
    assert passes == [0.0, 0.0, 1.0]


SIGMA_Y, PULLED, BACK = 2.0, 8e-3, 1e-3


def _plastic_strip(space, node, rows):
    """The strip on ``space``, its nodes in the first ``rows`` rows, perfectly
    plastic: its right end moves to give the strain ``PULLED`` at t = 1, past
    the yield strain, then comes back by the strain ``BACK``."""
    solid = pc.model.plasticity_perfect(space, "plane_stress")
    moved, support = _fix(solid, [node(NX, j) for j in range(rows)], "u_x")
    model = (
        solid
        | moved
        | _fix(solid, [node(0, j) for j in range(rows)], "u_x")[0]
        | _fix(solid, [node(i, 0) for i in range(NX + 1)], "u_y")[0]
    )
    strains = [(0.0, 0.0), (1.0, PULLED), (2.0, PULLED - BACK)]
    return {
        "model": model,
        "materials": pc.element_field.material_field(
            solid, [("E", E), ("nu", NU), ("sigma_y", SIGMA_Y)]
        ),
        "loads": pc.Evolution(
            [(t, _value(support, "imposed", strain * L)) for t, strain in strains],
            abscissa_type="t",
        ),
    }


def _lower_half(mesh, fes, node):
    lower = [node(i, j) for j in range(2) for i in range(NX + 1)]
    return fes.restrict(pc.mesh.elements_on(mesh, pc.mesh.poi1_from_nodes(lower)))


def _piloted_strip(region):
    """The strip under indirect control, pulled by a unit traction on the right
    edge of its lower half, which loses its upper half after the first step.
    ``region`` picks the piloting region among the whole strip, its lower half
    and its upper half. Returns the law of the whole strip and the data."""
    mesh, fes, node = _strip()
    half = _lower_half(mesh, fes, node)

    def problem(space, rows):
        solid = pc.model.elasticity(space, "plane_stress")
        left = [node(0, j) for j in range(rows)]
        bottom = [node(i, 0) for i in range(NX + 1)]
        model = solid | _fix(solid, left, "u_x")[0] | _fix(solid, bottom, "u_y")[0]
        materials = pc.element_field.material_field(solid, [("E", E), ("nu", NU)])
        return solid, {"model": model, "materials": materials}

    solid, whole = problem(fes, NY + 1)
    lower, halved = problem(half, 2)
    rest = pc.mesh.difference(mesh, half.mesh())
    upper = pc.model.elasticity(fes.restrict(rest), "plane_stress")
    data = {
        **whole,
        "times": [0.0, 1.0, 2.0, 3.0],
        "indirect_control": {
            "load": _edge_traction([node(NX, 0), node(NX, 1)], "f_x", H / 2),
            "increment": 1e-3,
            "region": {"whole": solid, "lower": lower, "upper": upper}[region],
        },
        "hooks": {"after_step": lambda data, state: halved},
    }
    return solid, data


@pytest.mark.parametrize("region", ["whole", "lower"])
def test_indirect_control_measures_the_cells_the_model_still_has(region):
    """The lower half left alone is in uniform tension, σ = η: ‖ε‖ =
    √(1 + ν²) σ / E grows by Δτ in the third step. The cells taken out are not
    measured, even when the region names them."""
    _solid, data = _piloted_strip(region)
    pc.stepping.step_by_step(data)
    second, third = (record["load_multiplier"] for record in data["results"][2:])
    expected = E * 1e-3 / (1.0 + NU**2) ** 0.5
    assert third - second == pytest.approx(expected, rel=1e-6)


def test_indirect_control_follows_its_region_and_refuses_to_lose_it():
    """In the first step the sum of the strain components grows by Δτ at the
    most strained point of the region, the upper half, and by more in the lower
    half, which is the one pulled. Without the upper half there is nothing left
    to measure."""
    solid, data = _piloted_strip("upper")
    materials = data["materials"]
    with pytest.raises(ValueError, match="region.*no cell of the mechanical model"):
        pc.stepping.step_by_step(data)
    strain = pc.element_field.strain(
        solid, data["results"][1]["displacement"], materials
    )
    total = pc.field.psca(strain, strain * 0.0 + 1.0)
    upper = data["indirect_control"]["region"].fespace()
    assert total.restrict(upper).max() == pytest.approx(1e-3, rel=1e-6)
    assert total.max() > 1.1e-3


def test_cells_taken_out_leave_the_others_their_plastic_strain():
    """A strip pulled past its yield stress loses its upper half, then is let
    back by Δε: the lower half unloads elastically, σ = σ_y − E Δε, with the
    plastic strain it had."""
    mesh, fes, node = _strip()
    halved = _plastic_strip(_lower_half(mesh, fes, node), node, 2)
    data = {
        **_plastic_strip(fes, node, NY + 1),
        "times": [0.0, 1.0, 2.0],
        "hooks": {"after_step": lambda data, state: halved},
    }
    pc.stepping.step_by_step(data)
    _, full, half = data["results"]
    # Resumed at t = 1 with the halved strip, from the record of the whole one.
    resumed = {**halved, "times": [0.0, 1.0, 2.0], "initial": full}
    pc.stepping.step_by_step(resumed)
    again = resumed["results"][-1]
    for record, stress, height, rows in (
        (full, SIGMA_Y, H, NY + 1),
        (half, SIGMA_Y - E * BACK, H / 2, 2),
        (again, SIGMA_Y - E * BACK, H / 2, 2),
    ):
        behaviour = record["behaviour"]
        for extreme in (behaviour.min, behaviour.max):
            assert extreme("sigma_xx") == pytest.approx(stress, rel=1e-4)
            assert extreme("p") == pytest.approx(PULLED - SIGMA_Y / E, rel=1e-3)
        left = sum(record["reactions"].value(node(0, j), "f_x") for j in range(rows))
        assert left == pytest.approx(-stress * height, rel=1e-4)


def test_cells_put_back_within_a_step_find_their_state():
    """The upper half of the same strip is taken out at the first coupling
    pass of the second step and put back at the next one: the whole strip
    unloads elastically, each cell from the plastic strain it had."""
    mesh, fes, node = _strip()
    conduction = pc.model.heat_conduction(fes)
    heat = conduction | _fix(conduction, [node(0, 0)], "T")[0]
    conductivity = pc.element_field.material_field(conduction, [("k", 1.0)])

    def heated(problem):
        return problem | {
            "model": problem["model"] | heat,
            "materials": problem["materials"] | conductivity,
        }

    whole = heated(_plastic_strip(fes, node, NY + 1))
    halved = heated(_plastic_strip(_lower_half(mesh, fes, node), node, 2))
    passes = []

    def out_then_back(data, state, mechanics):
        if state.time == 1.0:
            passes.append(mechanics)
            return halved if len(passes) == 1 else whole

    data = {
        **whole,
        "times": [0.0, 1.0, 2.0],
        "coherence": True,
        "hooks": {"after_mechanics": out_then_back},
    }
    pc.stepping.step_by_step(data)
    assert len(passes) > 2
    behaviour = data["results"][-1]["behaviour"]
    for extreme in (behaviour.min, behaviour.max):
        assert extreme("sigma_xx") == pytest.approx(SIGMA_Y - E * BACK, rel=1e-4)


def test_a_law_put_in_place_of_another_starts_at_rest():
    """A porous law replaces an elastic one after the first step: its porosity
    starts from ``f_0``, where the elastic law kept none, and stays there under
    a load that yields nothing."""
    _mesh, fes, node = _strip()
    left = [node(0, j) for j in range(NY + 1)]
    bottom = [node(i, 0) for i in range(NX + 1)]
    right = [node(NX, j) for j in range(NY + 1)]

    def held(law):
        return law | _fix(law, left, "u_x")[0] | _fix(law, bottom, "u_y")[0]

    elastic = held(pc.model.elasticity(fes, "plane_strain"))
    porous = held(pc.model.gurson(fes, "plane_strain"))
    f_0 = 0.05
    material = {"E": E, "nu": NU, "sigma_y": 10.0, "q_1": 1.5, "q_2": 1.0}
    material |= {"q_3": 2.25, "f_0": f_0, "f_c": 0.15, "f_f": 0.25}
    materials = pc.element_field.material_field(porous, list(material.items()))
    data = {
        "model": elastic,
        "times": [0.0, 1.0, 2.0],
        "materials": materials,
        "loads": _edge_traction(right, "f_x", H),
        "hooks": {"after_step": lambda data, state: {"model": porous}},
    }
    pc.stepping.step_by_step(data)
    behaviour = data["results"][-1]["behaviour"]
    assert behaviour.min("porosity") == pytest.approx(f_0, rel=1e-12)
    assert behaviour.max("porosity") == pytest.approx(f_0, rel=1e-12)


def test_a_law_on_other_gauss_points_comes_beside_and_goes():
    """An elastic strip in tension, doubled during one step by the same law
    under reduced integration: it is then twice as stiff. No state is lost, so
    neither change is refused."""
    mesh, node, solid, _materials, unit = _pulled_strip()
    reduced = pc.model.elasticity(
        pc.FiniteElementSpace(mesh, quadrature="REDUCED"), "plane_stress"
    )
    models = {1.0: solid | reduced, 2.0: solid}
    data = {
        "model": solid,
        "times": [0.0, 1.0, 2.0, 3.0],
        "materials": pc.element_field.material_field(
            solid | reduced, [("E", E), ("nu", NU)]
        ),
        "loads": unit,
        "hooks": {
            "after_step": lambda data, state: (
                {"model": models[state.time]} if state.time in models else None
            )
        },
    }
    pc.stepping.step_by_step(data)
    end = node(NX, 0)
    assert [
        record["displacement"].value(end, "u_x") * E / L for record in data["results"]
    ] == pytest.approx([0.0, 1.0, 0.5, 1.0], rel=1e-9)


@pytest.mark.parametrize(
    "physics, left, message",
    [
        ("solid", "both", "adds a thermal model"),
        ("conduction", "both", "adds a mechanical model"),
        ("both", "solid", "takes away the thermal model"),
        ("both", "conduction", "takes away the mechanical model"),
    ],
)
def test_a_computation_keeps_its_physics(physics, left, message):
    _mesh, node, solid, _materials, _unit = _pulled_strip()
    conduction = pc.model.heat_conduction(solid.fespace())
    conduction = conduction | _fix(conduction, [node(0, 0)], "T")[0]
    models = {"solid": solid, "conduction": conduction, "both": solid | conduction}
    data = {
        "model": models[physics],
        "times": [0.0, 1.0, 2.0],
        "materials": pc.element_field.material_field(
            solid | conduction, [("E", E), ("nu", NU), ("k", 1.0)]
        ),
        "hooks": {"after_step": lambda data, state: {"model": models[left]}},
    }
    with pytest.raises(ValueError, match=message):
        pc.stepping.step_by_step(data)


@pytest.mark.parametrize(
    "returned, message",
    [
        (lambda solid, wider, reduced: {"times": [0.0, 1.0]}, "returned times"),
        (lambda solid, wider, reduced: 1.0, "returned float"),
        (
            lambda solid, wider, reduced: {"model": wider},
            r"adds 5 node\(s\) to the ther",
        ),
        (
            lambda solid, wider, reduced: {"model": reduced},
            "another interpolation or q",
        ),
    ],
)
def test_what_a_hook_returns_is_checked(returned, message):
    mesh, node, solid, _materials, _unit = _pulled_strip()
    lower = [node(i, j) for j in range(2) for i in range(NX + 1)]
    part = pc.mesh.elements_on(mesh, pc.mesh.poi1_from_nodes(lower))
    conduction = pc.model.heat_conduction(solid.fespace().restrict(part))
    wider = pc.model.heat_conduction(solid.fespace())
    reduced = pc.model.heat_conduction(
        pc.FiniteElementSpace(part, quadrature="REDUCED")
    )
    materials = pc.element_field.material_field(
        solid | conduction | wider | reduced, [("E", E), ("nu", NU), ("k", 1.0)]
    )
    data = {
        "model": conduction | _fix(conduction, [node(0, 0)], "T")[0],
        "times": [0.0, 1.0, 2.0],
        "materials": materials,
        "hooks": {"after_step": lambda data, state: returned(solid, wider, reduced)},
    }
    with pytest.raises(ValueError, match=message):
        pc.stepping.step_by_step(data)


def test_coupling_passes_settle_on_the_one_pass_answer():
    """Without a feedback of the mechanics on the heat, a second pass gives the
    same temperature: the coherence test stops there, on the same result."""
    _mesh, fes, node = _strip()
    conduction = pc.model.heat_conduction(fes)
    solid = pc.model.elasticity(fes, "plane_stress")
    left = [node(0, j) for j in range(NY + 1)]
    bottom = [node(i, 0) for i in range(NX + 1)]
    hot, hot_support = _fix(conduction, left, "T")
    model = (
        conduction
        | solid
        | hot
        | _fix(solid, left, "u_x")[0]
        | _fix(solid, bottom, "u_y")[0]
    )
    materials = pc.element_field.material_field(
        model, [("k", 1.0), ("E", E), ("nu", NU), ("alpha", 1e-5)]
    )
    answers = []
    for coherence in (False, True):
        data = {
            "model": model,
            "times": [0.0, 1.0],
            "materials": materials,
            "loads": _value(hot_support, "imposed", 50.0),
            "coherence": coherence,
        }
        pc.stepping.step_by_step(data)
        answers.append(data["results"][-1]["displacement"].value(node(NX, NY), "u_x"))
    assert answers[1] == pytest.approx(answers[0], rel=1e-12)


def _heated_and_pulled_strip(scheme):
    """A strip heated from its left edge and pulled under indirect control, in
    three steps: every place of the stepping that solves is gone through."""
    _mesh, fes, node = _strip()
    conduction = pc.model.heat_conduction(fes)
    solid = pc.model.elasticity(fes, "plane_stress")
    left = [node(0, j) for j in range(NY + 1)]
    right = [node(NX, j) for j in range(NY + 1)]
    bottom = [node(i, 0) for i in range(NX + 1)]
    hot, hot_support = _fix(conduction, left, "T")
    model = (
        conduction
        | solid
        | hot
        | _fix(solid, left, "u_x")[0]
        | _fix(solid, bottom, "u_y")[0]
    )
    constants = {"k": 1.0, "rho": 1.0, "cp": 1.0, "E": E, "nu": NU, "alpha": 1e-5}
    data = {
        "model": model,
        "times": [0.0, 1.0, 2.0, 3.0],
        "materials": pc.element_field.material_field(model, list(constants.items())),
        "loads": _value(hot_support, "imposed", 50.0),
        "heat_scheme": scheme,
        "indirect_control": {
            "load": _edge_traction(right, "f_x", H),
            "increment": 1e-3,
        },
    }
    return node, data


@pytest.mark.parametrize("scheme", ["nonlinear", "linear", "dupont"])
def test_the_lu_takes_over_from_whichever_solve_is_refused(scheme, monkeypatch):
    """Every solve goes to ``ldlt``. When one of them is refused, whichever it
    is, the LU does it again and does the later ones of the same physics, the
    other physics stays on ``ldlt``, and the results are the same."""
    node, data = _heated_and_pulled_strip(scheme)
    solve, asked, refused = pc.solver.solve, [], None

    def refusing(matrix, rhs, method="lu"):
        asked.append(("q" in rhs.components(), method))
        if len(asked) - 1 == refused:
            raise RuntimeError("refused")
        return solve(matrix, rhs, method=method)

    def run():
        asked.clear()
        pc.stepping.step_by_step(data)
        last = data["results"][-1]
        return [
            last["temperature"].value(node(NX, 1), "T"),
            last["displacement"].value(node(NX, 1), "u_x"),
            last["load_multiplier"],
        ]

    monkeypatch.setattr(pc.solver, "solve", refusing)
    reference = run()
    usual = list(asked)
    assert {method for _, method in usual} == {"ldlt"}
    for refused in range(len(usual)):
        assert run() == pytest.approx(reference, rel=1e-9)
        heat, _ = asked[refused]
        for is_heat, method in asked[refused + 1 :]:
            assert method == ("lu" if is_heat == heat else "ldlt")
        assert len(asked) == len(usual) + 1


@pytest.mark.parametrize("scheme", ["nonlinear", "linear", "dupont"])
def test_each_solve_goes_by_the_symmetry_of_its_matrix(scheme, monkeypatch):
    """In the second step, the tangents carry one coefficient without its
    mirror, as those of a law without symmetry do: that step goes to ``ldmt``,
    in both physics, and the steps before and after it to ``ldlt``."""
    node, data = _heated_and_pulled_strip(scheme)
    row, column = (pc.mesh.poi1_from_nodes([node(i, 1)]) for i in (1, 2))
    solve, tangent, steps = pc.solver.solve, pc.matrix.tangent, []
    asked = {"q": [], "f_x": []}

    def lopsided(model, *state, **options):
        k = tangent(model, *state, **options)
        if len(steps) != 1:
            return k
        dual, primal = ("q", "T") if "thermal" in k.physics() else ("f_x", "u_x")
        one_way = pc.Matrix.block(row, column, [dual], [primal])
        one_way[0].add_entry(node(1, 1), dual, node(2, 1), primal, 1e-3)
        one_way.assemble()
        return k + one_way

    def recording(matrix, rhs, method="lu"):
        for dual in asked.keys() & set(rhs.components()):
            asked[dual].append((matrix.symmetric, method))
        return solve(matrix, rhs, method=method)

    monkeypatch.setattr(pc.matrix, "tangent", lopsided)
    monkeypatch.setattr(pc.solver, "solve", recording)
    data |= {"tangent": True, "hooks": {"after_step": lambda _, s: steps.append(s)}}
    pc.stepping.step_by_step(data)
    for solves in asked.values():
        in_turn = [choice for choice, _ in itertools.groupby(solves)]
        assert in_turn == [(True, "ldlt"), (False, "ldmt"), (True, "ldlt")]


@pytest.mark.parametrize(
    "extra, message",
    [
        ({"friction": True}, "friction"),
        ({"coherence": True, "adaptive_step": True}, "coherence"),
        ({"heat_scheme": "explicit"}, "heat_scheme"),
        ({"hooks": {"automatic_measure": lambda *_: 1.0}}, "automatic_measure"),
    ],
)
def test_options_refuse_what_they_cannot_do(extra, message):
    _mesh, _node, model, materials, _unit = _pulled_strip()
    data = {"model": model, "times": [0.0, 1.0], "materials": materials, **extra}
    with pytest.raises(ValueError, match=message):
        pc.stepping.step_by_step(data)
