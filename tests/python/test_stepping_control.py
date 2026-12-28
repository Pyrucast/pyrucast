"""Contact, load control, adaptive steps, coupling passes and hooks of the
step-by-step (``pyrucast.stepping``), each against a closed-form answer."""

import itertools

import pyrucast as pc
import pytest

E, NU = 1000.0, 0.25
NX, NY, L, H = 4, 2, 2.0, 1.0


def _strip():
    """A NX×NY QUA4 strip on [0, L]×[0, H]: (mesh, fes, grid), the node of
    column ``i`` and row ``j`` being ``grid[i][j]``."""
    c = pc.Coords(2)
    grid = [
        [c.add_node([i * L / NX, j * H / NY]) for j in range(NY + 1)]
        for i in range(NX + 1)
    ]
    mesh = pc.Mesh(c, "QUA4")
    for left, right in itertools.pairwise(grid):
        for j in range(NY):
            mesh.unit().add_cell([left[j], right[j], right[j + 1], left[j + 1]])
    return mesh, pc.FiniteElementSpace(mesh), grid


def _edge_traction(nodes, component, total):
    """Nodal forces of a uniform traction of resultant ``total`` along an edge
    of equal segments: half a share at each end."""
    support = pc.mesh.poi1_from_nodes(nodes)
    share = total / (len(nodes) - 1)
    values = [0.5 * share] + [share] * (len(nodes) - 2) + [0.5 * share]
    return pc.NodeField(support, [component], values=values)


def test_contact_stops_the_strip_on_the_floor():
    """A strip hangs from its top edge (held in y, and in x at one corner) and
    is pulled down by its bottom edge. Uniform tension σ = t stretches it by
    t H / E until its bottom meets the floor a gap g below; from then on the
    bottom stays at −g and the floor takes the rest, (t − E g / H)·L."""
    gap = 0.02
    _mesh, fes, grid = _strip()
    solid = pc.model.elasticity(fes, "plane_stress")
    top = [column[NY] for column in grid]
    bottom = [column[0] for column in grid]
    floor = pc.model.dirichlet(pc.mesh.poi1_from_nodes(bottom), solid, "u_y", ">=")
    model = (
        solid
        | pc.model.dirichlet(pc.mesh.poi1_from_nodes(top), solid, "u_y")
        | pc.model.dirichlet(pc.mesh.poi1_from_nodes([grid[0][NY]]), solid, "u_x")
    )
    model = model | floor
    materials = pc.element_field.material_field(solid, [("E", E), ("nu", NU)])
    pull = _edge_traction(bottom, "f_y", -1.0 * L)
    floor_at = pc.NodeField(floor.multiplier_mesh(), [("imposed", -gap)])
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


def _on_rollers(law, grid):
    """``law`` on the strip, held at x = 0 (in x) and y = 0 (in y)."""
    bottom = [column[0] for column in grid]
    return (
        law
        | pc.model.dirichlet(pc.mesh.poi1_from_nodes(grid[0]), law, "u_x")
        | pc.model.dirichlet(pc.mesh.poi1_from_nodes(bottom), law, "u_y")
    )


def _pulled_strip():
    """A plane-stress strip on rollers, with a unit traction on its right edge:
    uniform uniaxial σ_xx."""
    mesh, fes, grid = _strip()
    model = _on_rollers(pc.model.elasticity(fes, "plane_stress"), grid)
    materials = pc.element_field.material_field(model, [("E", E), ("nu", NU)])
    return mesh, grid, model, materials, _edge_traction(grid[NX], "f_x", H)


def test_automatic_control_cuts_a_large_step_and_lands_on_the_target():
    """A step straining 5e-3 under a control aiming at 1e-3 per step is cut
    into several; the target is reached all the same, with the linear
    answer u_x = σ x / E."""
    _mesh, grid, model, materials, unit = _pulled_strip()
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
    assert last["displacement"].value(grid[NX][1], "u_x") == pytest.approx(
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
    _mesh, fes, grid = _strip()
    solid = pc.model.plasticity_perfect(fes, "plane_stress")
    pull = pc.model.dirichlet(pc.mesh.poi1_from_nodes(grid[NX]), solid, "u_x")
    model = _on_rollers(solid, grid) | pull
    materials = pc.element_field.material_field(
        model, [("E", E), ("nu", NU), ("sigma_y", sigma_y)]
    )
    data = {
        "model": model,
        "times": [0.0, 1.0, 2.0],
        "materials": materials,
        "loads": pc.Evolution(
            [
                (0.0, pc.NodeField(pull.multiplier_mesh(), [("imposed", 0.0)])),
                (2.0, pc.NodeField(pull.multiplier_mesh(), [("imposed", 8e-3 * L)])),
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
    _mesh, grid, model, materials, unit = _pulled_strip()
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
        grid[NX][0], "u_x"
    ) == pytest.approx(2.0 * L / E, rel=1e-9)


@pytest.mark.parametrize(
    "hook, heated, coherence, displaced",
    [
        ("after_heat", True, False, [2.0, 2.0]),
        ("after_mechanics", True, False, [1.0, 2.0]),
        ("after_mechanics", False, True, [2.0, 2.0]),
        ("after_step", False, False, [1.0, 2.0]),
    ],
)
def test_a_changed_load_serves_the_next_mechanics(hook, heated, coherence, displaced):
    """A hook doubles the load of a strip in tension: the mechanics that follows
    is the first to see it — in the same step after the heat, or after the
    mechanics with ``coherence``, which makes one more pass even when there is
    no temperature to agree on."""
    _mesh, grid, solid, materials, unit = _pulled_strip()
    data = {
        "model": solid,
        "times": [0.0, 1.0, 2.0],
        "materials": materials,
        "loads": unit,
        "coherence": coherence,
    }
    if heated:
        conduction = pc.model.heat_conduction(solid.fespace())
        data["model"] = (
            solid
            | conduction
            | pc.model.dirichlet(pc.mesh.poi1_from_nodes([grid[0][0]]), conduction, "T")
        )
        data["materials"] = materials | pc.element_field.material_field(
            conduction, [("k", 1.0)]
        )
    changed = {"loads": unit * 2.0}
    data["hooks"] = {hook: lambda *_: changed}
    pc.stepping.step_by_step(data)
    assert [
        record["displacement"].value(grid[NX][0], "u_x") * E / L
        for record in data["results"]
    ] == pytest.approx([0.0, *displaced], rel=1e-9)


@pytest.mark.parametrize("resumed", [False, True])
def test_entries_may_cover_only_the_instants_to_come(resumed):
    """A strip in tension whose modulus, read from a variable, is given from
    t = 1 on, by a hook or to the computation resumed there: E, then E / 2."""
    _mesh, grid, solid, materials, unit = _pulled_strip()
    softening = [
        (t, pc.ElementField(solid.fespace(), [("softening", s)]))
        for t, s in ((1.0, 0.0), (2.0, 1.0))
    ]
    late = {
        "materials": pc.Evolution(
            [(1.0, materials), (2.0, materials)], abscissa_type="t"
        ),
        "variables": pc.Evolution(softening, abscissa_type="t"),
        "material_laws": pc.Evolution(
            [(0.0, E), (1.0, E / 2.0)], abscissa_type="softening", ordinate_type="E"
        ),
    }
    data = {
        "model": solid,
        "times": [0.0, 1.0, 2.0],
        "materials": materials,
        "loads": unit,
    }
    if resumed:
        first = pc.stepping.step_by_step(dict(data))["results"][1]
        data |= {**late, "initial": first}
    else:
        data["hooks"] = {"after_step": lambda data, state: {1.0: late}.get(state.time)}
    pc.stepping.step_by_step(data)
    assert [
        record["displacement"].value(grid[NX][0], "u_x") * E / L
        for record in data["results"][-2:]
    ] == pytest.approx([1.0, 2.0], rel=1e-9)


@pytest.mark.parametrize("region", ["whole", "lower", "upper"])
def test_indirect_control_measures_the_cells_of_its_region(region):
    """A strip pulled on the right edge of its lower half, which loses its upper
    half after the first step. In that step the sum of the strain components
    grows by Δτ at the most strained point of the region. The lower half left
    alone is in uniform tension, σ = η: ‖ε‖ = √(1 + ν²) σ / E grows by Δτ in the
    third step, even when the region names the cells taken out. A region that
    has lost all its cells is refused."""
    mesh, grid, model, materials, _unit = _pulled_strip()
    whole, target = model.fespace(), 1e-3
    bottom = pc.mesh.points_on_line(mesh, [0.0, 0.0], [L, 0.0])
    lower = whole.restrict(pc.mesh.elements_on(mesh, bottom, strict=False))
    upper = whole.restrict(pc.mesh.difference(mesh, lower.mesh()))
    measured = {"whole": whole, "lower": lower, "upper": upper}[region]
    halved = {
        "model": pc.model.elasticity(lower, "plane_stress")
        | model.filter("constraint"),
        "materials": materials.restrict(lower),
    }
    data = {
        "model": model,
        "times": [0.0, 1.0, 2.0, 3.0],
        "materials": materials,
        "indirect_control": {
            "load": _edge_traction([grid[NX][0], grid[NX][1]], "f_x", H / 2),
            "increment": target,
            "region": pc.model.elasticity(measured, "plane_stress"),
        },
        "hooks": {"after_step": lambda *_: halved},
    }
    if region == "upper":
        with pytest.raises(ValueError, match="region.*no cell of the mechanical model"):
            pc.stepping.step_by_step(data)
    else:
        pc.stepping.step_by_step(data)
        second, third = (record["load_multiplier"] for record in data["results"][2:])
        assert third - second == pytest.approx(
            E * target / (1.0 + NU**2) ** 0.5, rel=1e-6
        )
    first = data["results"][1]["displacement"]
    strain = pc.element_field.strain(model, first, materials)
    total = pc.field.psca(strain, strain * 0.0 + 1.0)
    assert total.restrict(measured).max() == pytest.approx(target, rel=1e-6)


def test_indirect_control_measures_part_of_a_beam():
    """A beam pulled along its axis at its tip and at its middle: the strain of a
    beam reads its material, brought to the cells of the region. In the step the
    free half, the region, strains by Δτ, and the clamped half by twice as much."""
    c, target = pc.Coords(2), 1e-3
    line = pc.mesh.line(c.add_node([0.0, 0.0]), c.add_node([L, 0.0]), 4)
    fes = pc.FiniteElementSpace(line, "MODEL_EMBEDDED")
    beam = pc.model.timoshenko(fes)
    clamp = pc.mesh.poi1_from_nodes([line.node(0, 0, 0)])
    model = beam
    for name in ("u_x", "u_y", "r_z"):
        model = model | pc.model.dirichlet(clamp, beam, name)
    materials = beam.material_field(
        [("E", E), ("G", E / 2.5), ("A", 0.1), ("A_s", 0.08), ("I", 1e-3)]
    )
    pulled = pc.mesh.poi1_from_nodes([line.node(0, 2, 0), line.node(0, 3, 1)])
    right = pulled | pc.mesh.poi1_from_nodes([line.node(0, 3, 0)])
    free = pc.mesh.elements_on(line, right)
    data = {
        "model": model,
        "times": [0.0, 1.0],
        "materials": materials,
        "indirect_control": {
            "load": pc.NodeField(pulled, [("f_x", 1.0)]),
            "increment": target,
            "region": beam.restrict(free),
        },
    }
    pc.stepping.step_by_step(data)
    moved = data["results"][1]["displacement"]
    strain = pc.element_field.strain(beam, moved, materials)
    total = pc.field.psca(strain, strain * 0.0 + 1.0)
    assert total.restrict(fes.restrict(free)).max() == pytest.approx(target, rel=1e-6)
    assert total.max() == pytest.approx(2.0 * target, rel=1e-6)


@pytest.mark.parametrize("region", ["bar", "beyond"])
def test_indirect_control_measures_the_laws_and_not_the_exchanges(region):
    """A bar on the first half of a line glued to the ground, pulled at its tip.
    An exchange has no strain: the one with the ground, which the region holds in
    part, leaves the bar measured alone, and strained by Δτ at its tip. Beyond
    the bar only the exchange is left: the region is refused."""
    c, target = pc.Coords(1), 1e-3
    line, ground = (
        pc.FiniteElementSpace(pc.mesh.line(c.add_node([0.0]), c.add_node([L]), 4))
        for _ in range(2)
    )
    cells = line.mesh()
    root, tip = cells.node(0, 0, 0), cells.node(0, 2, 0)
    half = pc.mesh.elements_on(
        cells, pc.mesh.poi1_from_nodes([root, cells.node(0, 1, 0), tip])
    )
    beyond = pc.mesh.difference(cells, half)
    bar = pc.model.truss(line.restrict(half))
    glued = bar | pc.model.interface_transfer(line, ground, bar, ["u_x"])
    held = pc.mesh.poi1_from_nodes([root]) | pc.mesh.to_poi1(ground.mesh())
    materials = pc.element_field.material_field(
        glued, [("E", E), ("A", 1.0), ("h_u_x", E)]
    )
    data = {
        "model": glued | pc.model.dirichlet(held, bar, "u_x"),
        "times": [0.0, 1.0],
        "materials": materials,
        "indirect_control": {
            "load": pc.NodeField(pc.mesh.poi1_from_nodes([tip]), [("f_x", 1.0)]),
            "increment": target,
            "region": pc.model.truss(
                line.restrict({"bar": half, "beyond": beyond}[region])
            ),
        },
    }
    if region == "beyond":
        with pytest.raises(ValueError, match="region.*no cell of the mechanical model"):
            pc.stepping.step_by_step(data)
    else:
        pc.stepping.step_by_step(data)
        moved = data["results"][1]["displacement"]
        strain = pc.element_field.strain(bar, moved, materials)
        assert strain.max() == pytest.approx(target, rel=1e-6)


def test_cells_taken_out_leave_the_others_their_plastic_strain():
    """A perfectly plastic strip pulled past its yield stress, then let back by
    Δε: it unloads elastically, σ = σ_y − E Δε, with the plastic strain it had.
    So does its lower half when the upper one is taken out after the first step,
    by a hook or to resume from there, and so does the whole strip when the
    upper half is taken out in one pass of the second step and put back in the
    next one."""
    mesh, fes, grid = _strip()
    sigma_y, pulled, back = 2.0, 8e-3, 1e-3
    solid = pc.model.plasticity_perfect(fes, "plane_stress")
    pull = pc.model.dirichlet(pc.mesh.poi1_from_nodes(grid[NX]), solid, "u_x")
    whole = {
        "model": _on_rollers(solid, grid) | pull,
        "materials": pc.element_field.material_field(
            solid, [("E", E), ("nu", NU), ("sigma_y", sigma_y)]
        ),
    }
    bottom = pc.mesh.points_on_line(mesh, [0.0, 0.0], [L, 0.0])
    lower = fes.restrict(pc.mesh.elements_on(mesh, bottom, strict=False))
    halved = {
        "model": pc.model.plasticity_perfect(lower, "plane_stress")
        | whole["model"].filter("constraint"),
        "materials": whole["materials"].restrict(lower),
    }
    strains = [(0.0, 0.0), (1.0, pulled), (2.0, pulled - back)]
    data = {
        **whole,
        "times": [0.0, 1.0, 2.0],
        "loads": pc.Evolution(
            [
                (t, pc.NodeField(pull.multiplier_mesh(), [("imposed", strain * L)]))
                for t, strain in strains
            ],
            abscissa_type="t",
        ),
    }
    run = pc.stepping.step_by_step
    cut = run(data | {"hooks": {"after_step": lambda *_: halved}})["results"]
    resumed = run(data | halved | {"initial": cut[1]})["results"]
    passes = iter([None, halved, whole, None])
    put_back = run(
        data
        | {"coherence": True, "hooks": {"after_mechanics": lambda *_: next(passes)}}
    )["results"]
    assert next(passes, "all made") == "all made"
    unloaded = sigma_y - E * back
    for record, stress, height in (
        (cut[1], sigma_y, H),
        (cut[2], unloaded, H / 2),
        (resumed[1], unloaded, H / 2),
        (put_back[2], unloaded, H),
    ):
        behaviour = record["behaviour"]
        for extreme in (behaviour.min, behaviour.max):
            assert extreme("sigma_xx") == pytest.approx(stress, rel=1e-4)
            assert extreme("p") == pytest.approx(pulled - sigma_y / E, rel=1e-3)
        held = sum(record["reactions"].value(node, "f_x") for node in grid[0])
        assert held == pytest.approx(-stress * height, rel=1e-4)


def test_a_law_put_in_place_of_another_starts_at_rest():
    """A porous law replaces an elastic one after the first step: its porosity
    starts from ``f_0``, where the elastic law kept none, and stays there under
    a load that yields nothing."""
    _mesh, fes, grid = _strip()
    elastic = _on_rollers(pc.model.elasticity(fes, "plane_strain"), grid)
    porous = _on_rollers(pc.model.gurson(fes, "plane_strain"), grid)
    f_0 = 0.05
    constants = [("E", E), ("nu", NU), ("sigma_y", 10.0), ("q_1", 1.5), ("q_2", 1.0)]
    porosity = [("q_3", 2.25), ("f_0", f_0), ("f_c", 0.15), ("f_f", 0.25)]
    data = {
        "model": elastic,
        "times": [0.0, 1.0, 2.0],
        "materials": pc.element_field.material_field(porous, constants + porosity),
        "loads": _edge_traction(grid[NX], "f_x", H),
        "hooks": {"after_step": lambda *_: {"model": porous}},
    }
    pc.stepping.step_by_step(data)
    behaviour = data["results"][-1]["behaviour"]
    assert behaviour.min("porosity") == pytest.approx(f_0, rel=1e-12)
    assert behaviour.max("porosity") == pytest.approx(f_0, rel=1e-12)


def test_a_law_on_other_gauss_points_comes_beside_and_goes():
    """An elastic strip in tension, doubled during one step by the same law
    under reduced integration: it is then twice as stiff. No state is lost, so
    neither change is refused."""
    mesh, grid, solid, _materials, unit = _pulled_strip()
    reduced = pc.model.elasticity(
        pc.FiniteElementSpace(mesh, quadrature="REDUCED"), "plane_stress"
    )
    changes = {1.0: {"model": solid | reduced}, 2.0: {"model": solid}}
    data = {
        "model": solid,
        "times": [0.0, 1.0, 2.0, 3.0],
        "materials": pc.element_field.material_field(
            solid | reduced, [("E", E), ("nu", NU)]
        ),
        "loads": unit,
        "hooks": {"after_step": lambda data, state: changes.get(state.time)},
    }
    pc.stepping.step_by_step(data)
    assert [
        record["displacement"].value(grid[NX][0], "u_x") * E / L
        for record in data["results"]
    ] == pytest.approx([0.0, 1.0, 0.5, 1.0], rel=1e-9)


def test_what_a_hook_returns_is_checked():
    """The computation keeps its physics, its nodes and the Gauss points of its
    cells; a hook returns entries of ``data`` that say what is solved."""
    mesh, grid, solid, _materials, _unit = _pulled_strip()
    bottom = pc.mesh.points_on_line(mesh, [0.0, 0.0], [L, 0.0])
    lower = pc.mesh.elements_on(mesh, bottom, strict=False)
    conduction = pc.model.heat_conduction(solid.fespace().restrict(lower))
    conduction = conduction | pc.model.dirichlet(
        pc.mesh.poi1_from_nodes([grid[0][0]]), conduction, "T"
    )
    both = solid | conduction
    wider = pc.model.heat_conduction(solid.fespace())
    reduced = pc.model.heat_conduction(
        pc.FiniteElementSpace(lower, quadrature="REDUCED")
    )
    data = {
        "times": [0.0, 1.0, 2.0],
        "materials": pc.element_field.material_field(
            both | wider | reduced, [("E", E), ("nu", NU), ("k", 1.0)]
        ),
    }
    for model, returned, message in (
        (solid, {"model": both}, "adds a thermal model"),
        (conduction, {"model": both}, "adds a mechanical model"),
        (both, {"model": solid}, "takes away the thermal model"),
        (both, {"model": conduction}, "takes away the mechanical model"),
        (conduction, {"model": wider}, r"adds 5 node\(s\) to the thermal model"),
        (conduction, {"model": reduced}, "another interpolation or quadrature"),
        (
            conduction,
            {"times": [0.0]},
            "returned {'times': .* expected None, or a dict",
        ),
        (conduction, 1.0, "returned 1.0 .* expected None, or a dict"),
    ):
        data |= {
            "model": model,
            "hooks": {"after_step": lambda *_, returned=returned: returned},
        }
        with pytest.raises(ValueError, match=message):
            pc.stepping.step_by_step(data)


def test_coupling_passes_settle_on_the_one_pass_answer():
    """Without a feedback of the mechanics on the heat, a second pass gives the
    same temperature: the coherence test stops there, on the same result."""
    _mesh, fes, grid = _strip()
    conduction = pc.model.heat_conduction(fes)
    solid = pc.model.elasticity(fes, "plane_stress")
    hot = pc.model.dirichlet(pc.mesh.poi1_from_nodes(grid[0]), conduction, "T")
    model = conduction | hot | _on_rollers(solid, grid)
    materials = pc.element_field.material_field(
        model, [("k", 1.0), ("E", E), ("nu", NU), ("alpha", 1e-5)]
    )
    answers = []
    for coherence in (False, True):
        data = {
            "model": model,
            "times": [0.0, 1.0],
            "materials": materials,
            "loads": pc.NodeField(hot.multiplier_mesh(), [("imposed", 50.0)]),
            "coherence": coherence,
        }
        pc.stepping.step_by_step(data)
        answers.append(data["results"][-1]["displacement"].value(grid[NX][NY], "u_x"))
    assert answers[1] == pytest.approx(answers[0], rel=1e-12)


def _heated_and_pulled_strip(scheme):
    """A strip heated from its left edge and pulled under indirect control, in
    three steps: every place of the stepping that solves is gone through."""
    _mesh, fes, grid = _strip()
    conduction = pc.model.heat_conduction(fes)
    solid = pc.model.elasticity(fes, "plane_stress")
    hot = pc.model.dirichlet(pc.mesh.poi1_from_nodes(grid[0]), conduction, "T")
    model = conduction | hot | _on_rollers(solid, grid)
    constants = {"k": 1.0, "rho": 1.0, "cp": 1.0, "E": E, "nu": NU, "alpha": 1e-5}
    data = {
        "model": model,
        "times": [0.0, 1.0, 2.0, 3.0],
        "materials": pc.element_field.material_field(model, list(constants.items())),
        "loads": pc.NodeField(hot.multiplier_mesh(), [("imposed", 50.0)]),
        "heat_scheme": scheme,
        "indirect_control": {
            "load": _edge_traction(grid[NX], "f_x", H),
            "increment": 1e-3,
        },
    }
    return grid, data


@pytest.mark.parametrize("scheme", ["nonlinear", "linear", "dupont"])
def test_the_lu_takes_over_from_whichever_solve_is_refused(scheme, monkeypatch):
    """Every solve goes to ``ldlt``. When one of them is refused, whichever it
    is, the LU does it again and does the later ones of the same physics, the
    other physics stays on ``ldlt``, and the results are the same."""
    grid, data = _heated_and_pulled_strip(scheme)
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
            last["temperature"].value(grid[NX][1], "T"),
            last["displacement"].value(grid[NX][1], "u_x"),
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
    grid, data = _heated_and_pulled_strip(scheme)
    row, column = (pc.mesh.poi1_from_nodes([grid[i][1]]) for i in (1, 2))
    solve, tangent, steps = pc.solver.solve, pc.matrix.tangent, []
    asked = {"q": [], "f_x": []}

    def lopsided(model, *state, **options):
        k = tangent(model, *state, **options)
        if len(steps) != 1:
            return k
        dual, primal = ("q", "T") if "thermal" in k.physics() else ("f_x", "u_x")
        one_way = pc.Matrix.block(row, column, [dual], [primal])
        one_way[0].add_entry(grid[1][1], dual, grid[2][1], primal, 1e-3)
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
