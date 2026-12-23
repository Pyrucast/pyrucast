"""Analytic cases of the mechanical step-by-step (``pyrucast.stepping``).

Each test sets a problem whose answer is known in closed form — or a property
the scheme must hold, such as Newmark's energy conservation — and checks the
loop against it, never against its own output.
"""

import pyrucast as pc
import pytest

E, NU, ALPHA = 200_000.0, 0.3, 1e-5
T_REF = 20.0
NX, NY, L, H = 4, 2, 4.0, 1.0


def _strip(nx=NX, ny=NY, length=L, height=H):
    """An nx×ny grid of QUA4 on [0, length]×[0, height]: (mesh, fes, node(i, j))."""
    c = pc.Coords(2)
    grid = [
        c.add_node([i * length / nx, j * height / ny])
        for j in range(ny + 1)
        for i in range(nx + 1)
    ]

    def node(i, j):
        return grid[j * (nx + 1) + i]

    mesh = pc.Mesh(c, "QUA4")
    for j in range(ny):
        for i in range(nx):
            mesh.unit().add_cell(
                [node(i, j), node(i + 1, j), node(i + 1, j + 1), node(i, j + 1)]
            )
    return mesh, pc.FiniteElementSpace(mesh), node


def _fix(target, nodes, variable, sense="="):
    """``variable`` held on ``nodes``, one multiplier per node; returns the
    constraint and its multiplier support (where an imposed value goes)."""
    constraint = pc.model.dirichlet(
        pc.mesh.poi1_from_nodes(nodes), target, variable, sense
    )
    return constraint, constraint.multiplier_mesh()


def _on(support, component, value):
    """A load field: ``value`` on ``component`` at every node of ``support``."""
    field = pc.NodeField(support, [component])
    field[0].add_to_component(component, value)
    return field


def _supported_strip(law="elasticity", **kinematics):
    """A plane-stress strip held at u_x = 0 on the left and u_y = 0 at the
    bottom: free to stretch and contract, rigid motions removed."""
    mesh, fes, node = _strip(**kinematics)
    if law == "elasticity":
        solid = pc.model.elasticity(fes, "plane_stress")
    else:
        solid = pc.model.plasticity_perfect(fes, "plane_stress")
    left = [node(0, j) for j in range(NY + 1)]
    bottom = [node(i, 0) for i in range(NX + 1)]
    model = solid | _fix(solid, left, "u_x")[0] | _fix(solid, bottom, "u_y")[0]
    return mesh, fes, node, solid, model


def test_free_thermal_expansion_is_stress_free():
    _mesh, fes, node = _strip()
    thermal = pc.model.heat_conduction(fes)
    solid = pc.model.elasticity(fes, "plane_stress")
    left = [node(0, j) for j in range(NY + 1)]
    right = [node(NX, j) for j in range(NY + 1)]
    bottom = [node(i, 0) for i in range(NX + 1)]
    hot, hot_support = _fix(thermal, left + right, "T")
    model = (
        thermal
        | solid
        | hot
        | _fix(solid, left, "u_x")[0]
        | _fix(solid, bottom, "u_y")[0]
    )
    materials = pc.element_field.material_field(
        model, [("k", 1.0), ("E", E), ("nu", NU), ("alpha", ALPHA)]
    )
    data = {
        "model": model,
        "times": [0.0, 1.0],
        "materials": materials,
        "loads": _on(hot_support, "imposed", 120.0),
        "t_ref": T_REF,
    }
    pc.stepping.step_by_step(data)
    last = data["results"][-1]
    assert last["converged"]
    for i in range(NX + 1):
        for j in range(NY + 1):
            x, y = i * L / NX, j * H / NY
            assert last["temperature"].value(node(i, j), "T") == pytest.approx(120.0)
            assert last["displacement"].value(node(i, j), "u_x") == pytest.approx(
                ALPHA * 100.0 * x, abs=1e-12
            )
            assert last["displacement"].value(node(i, j), "u_y") == pytest.approx(
                ALPHA * 100.0 * y, abs=1e-12
            )
    assert last["behaviour"].abs().max("sigma_xx") < 1e-6


def _solid(fes, law):
    """A plane-stress solid: linear elastic, or perfectly plastic."""
    if law == "elasticity":
        return pc.model.elasticity(fes, "plane_stress")
    return pc.model.plasticity_perfect(fes, "plane_stress")


def _clamped_bar(law="elasticity"):
    """A strip held in x at both ends and in y at the bottom: heated, it can
    only build a uniform σ_xx = −E α ΔT."""
    mesh, fes, node = _strip()
    solid = _solid(fes, law)
    ends = [node(0, j) for j in range(NY + 1)] + [node(NX, j) for j in range(NY + 1)]
    bottom = [node(i, 0) for i in range(NX + 1)]
    model = solid | _fix(solid, ends, "u_x")[0] | _fix(solid, bottom, "u_y")[0]
    return mesh, model


def _temperature(model, value):
    """A uniform prescribed temperature at the Gauss points of `model`."""
    return pc.ElementField(model.fespace(), [("T", value)])


def test_a_clamped_bar_carries_the_thermal_stress_of_a_prescribed_temperature():
    _mesh, model = _clamped_bar()
    materials = pc.element_field.material_field(
        model, [("E", E), ("nu", NU), ("alpha", ALPHA)]
    )
    heating = pc.Evolution(
        [(0.0, _temperature(model, T_REF)), (1.0, _temperature(model, 220.0))],
        abscissa_type="t",
    )
    data = {
        "model": model,
        "times": [0.0, 0.5, 1.0],
        "materials": materials,
        "variables": heating,
        "t_ref": T_REF,
    }
    pc.stepping.step_by_step(data)
    for record, heated in zip(data["results"], (0.0, 100.0, 200.0), strict=True):
        sigma = record["behaviour"]
        if heated == 0.0:
            # The first record carries the laws' rest state: no stress yet.
            assert sigma.abs().max("sigma_xx") == 0.0
            continue
        assert sigma.max("sigma_xx") == pytest.approx(-E * ALPHA * heated, rel=1e-9)
        assert sigma.min("sigma_xx") == pytest.approx(-E * ALPHA * heated, rel=1e-9)
        assert sigma.abs().max("sigma_yy") < 1e-6


@pytest.mark.parametrize("law", ["elasticity", "plasticity"])
def test_moduli_depending_on_temperature_keep_the_stress_secant(law):
    """E(T) read from a law: the stress stays the secant one, −E(T) α (T − T_ref),
    at every step — for an elastic law and for a plastic one below its yield
    stress, each computing its stress from its elastic strain with the moduli
    of the end of the step."""
    _mesh, model = _clamped_bar(law)
    materials = pc.element_field.material_field(
        model, [("E", E), ("nu", NU), ("alpha", ALPHA), ("sigma_y", 1e6)]
    )
    young = pc.Evolution(
        [(T_REF, E), (320.0, 0.5 * E)],
        abscissa_type="T",
        ordinate_type="E",
        out_of_range="extrapolate",
    )
    heating = pc.Evolution(
        [(0.0, _temperature(model, T_REF)), (3.0, _temperature(model, 320.0))],
        abscissa_type="t",
    )
    data = {
        "model": model,
        "times": [0.0, 1.0, 2.0, 3.0],
        "materials": materials,
        "material_laws": young,
        "variables": heating,
        "t_ref": T_REF,
    }
    pc.stepping.step_by_step(data)
    for record in data["results"][1:]:
        heated = 100.0 * record["time"]
        modulus = E * (1.0 - 0.5 * heated / 300.0)
        assert record["converged"]
        expected = -modulus * ALPHA * heated
        assert record["behaviour"].min("sigma_xx") == pytest.approx(expected, rel=1e-9)
        assert record["behaviour"].max("sigma_xx") == pytest.approx(expected, rel=1e-9)


def test_heating_then_pulling_equals_pulling_then_heating():
    """A secant law forgets the path: a bar heated (its modulus halving) then
    pulled ends with the stress of the bar pulled then heated,
    E(T)·(ε − α ΔT). An incremental law would carry the stress built under
    the other modulus."""
    young = pc.Evolution(
        [(T_REF, E), (220.0, 0.5 * E)],
        abscissa_type="T",
        ordinate_type="E",
        out_of_range="extrapolate",
    )
    finals = []
    for heat_first in (True, False):
        _mesh, _fes, node, solid, model = _supported_strip()
        right = [node(NX, j) for j in range(NY + 1)]
        pull, support = _fix(solid, right, "u_x")
        model = model | pull
        materials = pc.element_field.material_field(
            model, [("E", E), ("nu", NU), ("alpha", ALPHA)]
        )
        cold, hot = _temperature(model, T_REF), _temperature(model, 220.0)
        rest = _on(support, "imposed", 0.0)
        pulled = _on(support, "imposed", 3e-3 * L)
        if heat_first:
            temperature = pc.Evolution(
                [(0.0, cold), (1.0, hot), (2.0, hot)], abscissa_type="t"
            )
            loads = pc.Evolution(
                [(0.0, rest), (1.0, rest), (2.0, pulled)], abscissa_type="t"
            )
        else:
            temperature = pc.Evolution(
                [(0.0, cold), (1.0, cold), (2.0, hot)], abscissa_type="t"
            )
            loads = pc.Evolution(
                [(0.0, rest), (1.0, pulled), (2.0, pulled)], abscissa_type="t"
            )
        data = {
            "model": model,
            "times": [0.0, 0.5, 1.0, 1.5, 2.0],
            "materials": materials,
            "material_laws": young,
            "variables": temperature,
            "loads": loads,
            "t_ref": T_REF,
        }
        pc.stepping.step_by_step(data)
        finals.append(data["results"][-1]["behaviour"].max("sigma_xx"))
    expected = 0.5 * E * (3e-3 - ALPHA * 200.0)
    assert finals[0] == pytest.approx(expected, rel=1e-9)
    assert finals[1] == pytest.approx(expected, rel=1e-9)


def test_an_elastoplastic_bar_pulled_by_its_end_yields_at_sigma_y():
    """Uniaxial tension under an imposed end displacement: σ = E ε up to
    σ_y, then σ = σ_y and the plastic strain takes the rest."""
    sigma_y = 200.0
    _mesh, _fes, node, solid, model = _supported_strip("plasticity")
    right = [node(NX, j) for j in range(NY + 1)]
    pull, pull_support = _fix(solid, right, "u_x")
    model = model | pull
    materials = pc.element_field.material_field(
        model, [("E", E), ("nu", NU), ("sigma_y", sigma_y)]
    )
    stretch = pc.Evolution(
        [
            (0.0, _on(pull_support, "imposed", 0.0)),
            (1.0, _on(pull_support, "imposed", 4e-3 * L)),
        ],
        abscissa_type="t",
    )
    data = {
        "model": model,
        "times": [0.0, 0.1, 0.2, 0.5, 1.0],
        "materials": materials,
        "loads": stretch,
    }
    pc.stepping.step_by_step(data)
    for record in data["results"][1:]:
        strain = 4e-3 * record["time"]
        stress = min(E * strain, sigma_y)
        assert record["converged"]
        # To the equilibrium precision (1e-4, as Cast3M's default).
        assert record["behaviour"].max("sigma_xx") == pytest.approx(stress, rel=1e-4)
        assert record["behaviour"].min("sigma_xx") == pytest.approx(stress, rel=1e-4)
        assert record["behaviour"].max("p") == pytest.approx(
            max(strain - sigma_y / E, 0.0), abs=1e-4 * strain
        )
        # The support pulls back with the force the section carries.
        held = sum(record["reactions"].value(node(0, j), "f_x") for j in range(NY + 1))
        assert held == pytest.approx(-stress * H, rel=1e-4)


@pytest.mark.parametrize("solid_first", [True, False])
def test_a_non_associated_tangent_is_solved_without_the_lu(solid_first, monkeypatch):
    """Drucker-Prager with a dilatancy below its friction: the consistent
    tangent is not symmetric. Pushed past its limit, the strip settles on the
    answer of the elastic stiffness, and no solve is left to the LU — whichever
    of the solid and its supports the model holds first."""
    solve, asked = pc.solver.solve, []

    def recording(matrix, rhs, method="lu", **options):
        asked.append((matrix.symmetric, method))
        return solve(matrix, rhs, method=method, **options)

    monkeypatch.setattr(pc.solver, "solve", recording)

    def pushed(tangent):
        _mesh, fes, node = _strip()
        solid = pc.model.drucker_prager(fes, "plane_strain")
        left = [node(0, j) for j in range(NY + 1)]
        corner = [node(0, 0)]
        push, support = _fix(solid, [node(NX, j) for j in range(NY + 1)], "u_x")
        held = (
            _fix(solid, left, "u_x")[0]
            | _fix(solid, corner, "u_y")[0]
            | _fix(solid, [node(NX, 0)], "u_y")[0]
            | push
        )
        model = solid | held if solid_first else held | solid
        data = {
            "model": model,
            "times": [0.0, 0.5, 1.0],
            "materials": pc.element_field.material_field(
                model,
                [("E", E), ("nu", NU), ("friction", 0.3), ("k", 100.0), ("psi", 0.1)],
            ),
            "loads": pc.Evolution(
                [
                    (0.0, _on(support, "imposed", 0.0)),
                    (1.0, _on(support, "imposed", -4e-3 * L)),
                ],
                abscissa_type="t",
            ),
            "tangent": tangent,
            "precision": 1e-8,
        }
        pc.stepping.step_by_step(data)
        last = data["results"][-1]
        assert last["converged"] and last["behaviour"].max("p") > 0.0
        return last["displacement"].value(node(2, NY), "u_y")

    reference = pushed(False)
    asked.clear()
    assert pushed(True) == pytest.approx(reference, rel=1e-5)
    assert set(asked) == {(False, "ldmt")}


def test_newmark_conserves_the_energy_of_a_free_vibration():
    """Average acceleration (γ = ½, β = ¼) conserves ½ vᵀMv + ½ uᵀKu exactly
    for a linear free vibration: every step keeps the kinetic energy given at
    the start."""
    mesh, _fes, node, solid, model = _supported_strip()
    materials = pc.element_field.material_field(
        model, [("E", E), ("nu", NU), ("rho", 8e-9)]
    )
    data = {
        "model": model,
        "times": [k * 2e-6 for k in range(8)],
        "materials": materials,
        "dynamics": True,
        "initial": {"velocity": _ramp(mesh, node)},
    }
    pc.stepping.step_by_step(data)
    stiffness = pc.matrix.stiffness(solid, materials)
    mass = pc.matrix.mass(solid, materials)
    given = 0.5 * _quadratic(mass, _ramp(mesh, node))
    assert given > 0.0
    for record in data["results"][1:]:
        energy = 0.5 * _quadratic(mass, record["velocity"]) + 0.5 * _quadratic(
            stiffness, record["displacement"]
        )
        assert energy == pytest.approx(given, rel=1e-9)
    # And it does move: the displacement is not zero at the end.
    assert data["results"][-1]["displacement"].abs().max("u_x") > 0.0


def _ramp(mesh, node):
    """A velocity u̇_x = x (zero on the held edge), the shape of the first mode."""
    field = pc.NodeField(mesh, ["u_x", "u_y"])
    x = pc.node_field.positions(mesh, ["X"])
    for i in range(NX + 1):
        for j in range(NY + 1):
            field[0].set_value(node(i, j), "u_x", x.value(node(i, j), "X") * 1e3)
    return field


def _quadratic(matrix, field):
    """``xᵀ A x`` for a nodal ``field``: the product, brought back on the
    field's support, dotted with it."""
    product = matrix * field
    renamed = product.rename_component("f_x", "u_x").rename_component("f_y", "u_y")
    return pc.measure.xty(pc.node_field.restrict_like(renamed, field), field)


# ─── Material laws per material, and prescribed variables ───────────────────


def _two_layers():
    """A strip in two layers of QUA4 — steel below, copper above — held in x at
    both ends and in y at the bottom: (model, steel, copper, node(i, j))."""
    c = pc.Coords(2)
    grid = [
        c.add_node([i * L / NX, j * H / 2]) for j in range(3) for i in range(NX + 1)
    ]

    def node(i, j):
        return grid[j * (NX + 1) + i]

    def layer(j):
        mesh = pc.Mesh(c, "QUA4")
        for i in range(NX):
            mesh.unit().add_cell(
                [node(i, j), node(i + 1, j), node(i + 1, j + 1), node(i, j + 1)]
            )
        return pc.model.elasticity(pc.FiniteElementSpace(mesh), "plane_stress")

    steel, copper = layer(0), layer(1)
    both = steel | copper
    ends = [node(0, j) for j in range(3)] + [node(NX, j) for j in range(3)]
    bottom = [node(i, 0) for i in range(NX + 1)]
    model = both | _fix(both, ends, "u_x")[0] | _fix(both, bottom, "u_y")[0]
    return model, steel, copper, node


def test_each_material_reads_its_own_laws():
    # Steel and copper, each with its E(T) and ν(T) on its own subspace; the
    # copper's constants also carry E and ν, which its laws take over there.
    # Clamped in x and heated, each layer carries σ_xx = −E_i(T) α_i ΔT.
    model, steel, copper, _node = _two_layers()

    def law(name, points, solid):
        return pc.Evolution(
            points,
            abscissa_type="T",
            ordinate_type=name,
            out_of_range="clamp",
            support=solid.fespace(),
        )

    laws = (
        law("E", [(20.0, 210e3), (320.0, 190e3)], steel)
        | law("nu", [(20.0, 0.30), (320.0, 0.31)], steel)
        | law("E", [(20.0, 120e3), (320.0, 100e3)], copper)
        | law("nu", [(20.0, 0.34), (320.0, 0.36)], copper)
    )
    materials = pc.element_field.material_field(
        steel, [("alpha", 1.2e-5)]
    ) | pc.element_field.material_field(
        copper, [("E", 1.0), ("nu", 0.3), ("alpha", 1.7e-5)]
    )
    heated = pc.Evolution(
        [(0.0, _temperature(model, T_REF)), (1.0, _temperature(model, 320.0))],
        abscissa_type="t",
    )
    data = {
        "model": model,
        "times": [0.0, 1.0],
        "materials": materials,
        "material_laws": laws,
        "variables": heated,
        "t_ref": T_REF,
    }
    pc.stepping.step_by_step(data)
    last = data["results"][-1]
    assert last["temperature"] is None  # prescribed, not computed
    stress = last["behaviour"]
    for solid, e_hot, alpha in ((steel, 190e3, 1.2e-5), (copper, 100e3, 1.7e-5)):
        (zone,) = [z for z in stress if z.support() == solid.fespace()[0]]
        exact = -e_hot * alpha * (320.0 - T_REF)
        for cell in range(NX):
            assert zone.value(cell, 0, "sigma_xx") == pytest.approx(exact, rel=1e-12)
            assert abs(zone.value(cell, 0, "sigma_yy")) < 1e-9 * abs(exact)


def test_a_conduction_on_an_fe_space_of_its_own_reads_its_laws():
    # Steel and copper in series between T = 0 at the bottom and T = 100 at
    # the top, each conduction on an FE space apart from its elasticity's, k
    # given by a law on each conduction. The same flux crosses both layers:
    # the interface sits at T = 100·k_c/(k_s + k_c).
    solids, steel, copper, node = _two_layers()
    k_steel, k_copper = 50.0, 400.0
    steel_heat, copper_heat = (
        pc.model.heat_conduction(pc.FiniteElementSpace(solid.fespace().mesh()))
        for solid in (steel, copper)
    )
    heat = steel_heat | copper_heat
    cold, cold_support = _fix(heat, [node(i, 0) for i in range(NX + 1)], "T")
    hot, hot_support = _fix(heat, [node(i, 2) for i in range(NX + 1)], "T")

    def law(conduction, k):
        return pc.Evolution(
            [(0.0, k), (100.0, k)],
            abscissa_type="T",
            ordinate_type="k",
            support=conduction.fespace(),
        )

    data = {
        "model": solids | heat | cold | hot,
        "times": [0.0, 1.0],
        "materials": pc.element_field.material_field(steel, [("E", E), ("nu", NU)])
        | pc.element_field.material_field(copper, [("E", E), ("nu", NU)]),
        "material_laws": law(steel_heat, k_steel) | law(copper_heat, k_copper),
        "loads": _on(cold_support, "imposed", 0.0) | _on(hot_support, "imposed", 100.0),
    }
    pc.stepping.step_by_step(data)
    temperature = data["results"][-1]["temperature"]
    interface = 100.0 * k_copper / (k_steel + k_copper)
    for i in range(NX + 1):
        assert temperature.value(node(i, 1), "T") == pytest.approx(interface, rel=1e-12)


def _pulled_strip(materials_of, extra_of):
    """The supported strip pulled at its right end to 1e-3·L over t ∈ [0, 2]:
    the results of `step_by_step`. ``materials_of(model)`` gives the materials,
    ``extra_of(model)`` the other entries."""
    _mesh, _fes, node, solid, model = _supported_strip()
    pull, support = _fix(solid, [node(NX, j) for j in range(NY + 1)], "u_x")
    model = model | pull
    data = {
        "model": model,
        "times": [0.0, 1.0, 2.0],
        "materials": materials_of(model),
        "loads": pc.Evolution(
            [
                (0.0, _on(support, "imposed", 0.0)),
                (2.0, _on(support, "imposed", 1e-3 * L)),
            ],
            abscissa_type="t",
        ),
        "t_ref": T_REF,
        **extra_of(model),
    }
    pc.stepping.step_by_step(data)
    return data["results"]


def test_a_law_of_time_matches_an_evolution_of_materials():
    # E falling from E to E/2 over t ∈ [0, 2], given once as a law E(t), once
    # as an Evolution of material fields: the same results, step by step.
    def constants(model, young):
        return pc.element_field.material_field(model, [("E", young), ("nu", NU)])

    by_law = _pulled_strip(
        lambda model: pc.element_field.material_field(model, [("nu", NU)]),
        lambda model: {
            "material_laws": pc.Evolution(
                [(0.0, E), (2.0, 0.5 * E)], abscissa_type="t", ordinate_type="E"
            )
        },
    )
    by_fields = _pulled_strip(
        lambda model: pc.Evolution(
            [(0.0, constants(model, E)), (2.0, constants(model, 0.5 * E))],
            abscissa_type="t",
        ),
        lambda model: {},
    )

    # Two runs, two meshes: their fields are compared value by value.
    def values(field):
        return [v for zone in field for v in memoryview(zone).cast("B").cast("d")]

    for a, b in zip(by_law, by_fields, strict=True):
        for name in ("displacement", "behaviour"):
            assert values(a[name]) == pytest.approx(
                values(b[name]), rel=1e-12, abs=1e-15
            )


def test_each_curve_of_an_evolution_of_materials_keeps_its_policy():
    # nu and E tabulated over t ∈ [0, 1], nu raising out of range, E held
    # beyond it; a law gives nu. The curve of nu goes, the curve of E keeps
    # its own policy: at t = 2, E = E/2 and σ_xx = E/2 · 1e-3.
    def curve(model, name, first, last, out_of_range):
        return pc.Evolution(
            [
                (0.0, pc.element_field.material_field(model, [(name, first)])),
                (1.0, pc.element_field.material_field(model, [(name, last)])),
            ],
            out_of_range=out_of_range,
            abscissa_type="t",
        )

    results = _pulled_strip(
        lambda model: (
            curve(model, "nu", NU, NU, "error") | curve(model, "E", E, 0.5 * E, "clamp")
        ),
        lambda model: {
            "material_laws": pc.Evolution(
                [(0.0, NU), (2.0, NU)], abscissa_type="t", ordinate_type="nu"
            )
        },
    )
    stress = results[-1]["behaviour"]
    for extreme in (stress.max("sigma_xx"), stress.min("sigma_xx")):
        assert extreme == pytest.approx(0.5 * E * 1e-3, rel=1e-9)


def test_a_law_reads_a_provided_variable():
    # E(phi), phi a prescribed variable at the Gauss points, no temperature at
    # all: the pulled strip carries σ_xx = E(0.5)·ε = 0.75 E · 1e-3.
    results = _pulled_strip(
        lambda model: pc.element_field.material_field(model, [("nu", NU)]),
        lambda model: {
            "material_laws": pc.Evolution(
                [(0.0, E), (1.0, 0.5 * E)], abscissa_type="phi", ordinate_type="E"
            ),
            "variables": pc.ElementField(model.fespace(), [("phi", 0.5)]),
        },
    )
    stress = results[-1]["behaviour"]
    for extreme in (stress.max("sigma_xx"), stress.min("sigma_xx")):
        assert extreme == pytest.approx(0.75 * E * 1e-3, rel=1e-9)


# ─── Rigid motions: the round-off floor of the residual test ────────────────


def _translated_square(young, move):
    """The square of issue 51: a TRI3 mesh, u_x held on the bottom edge, the
    bottom edge translated in y by ``move`` — a rigid motion, no strain. The
    translation ramps from 0 to ``move`` over [0, 1]."""
    c = pc.Coords(dim=2)
    a, b = c.add_node([0.0, 0.0]), c.add_node([1.0, 0.0])
    d, e = c.add_node([1.0, 1.0]), c.add_node([0.0, 1.0])
    border = pc.mesh.consolidate(
        pc.mesh.line(a, b, 10)
        | pc.mesh.line(b, d, 10)
        | pc.mesh.line(d, e, 10)
        | pc.mesh.line(e, a, 10)
    )
    mesh = pc.mesh.triangulate_surface(border, "TRI3", size=0.1)
    bottom = pc.mesh.consolidate(pc.mesh.points_on_line(mesh, [0.0, 0.0], [1.0, 0.0]))
    solid = pc.model.elasticity(pc.FiniteElementSpace(mesh), "plane_stress")
    fix_x = pc.model.dirichlet(bottom, solid, "u_x")
    fix_y = pc.model.dirichlet(bottom, solid, "u_y")
    model = solid | fix_x | fix_y
    nodes = [bottom.node(0, i, 0) for i in range(bottom.cell_count)]
    load = fix_y.constraint_rhs([(n, move) for n in nodes])
    data = {
        "model": model,
        "times": [0.0, 1.0],
        "materials": pc.element_field.material_field(
            model, [("E", young), ("nu", 0.35)]
        ),
        "loads": pc.Evolution([(0.0, load * 0.0), (1.0, load)], abscissa_type="t"),
    }
    return data, mesh


def _every_node(mesh):
    """Every node of the mesh, once."""
    seen = {}
    for i in range(mesh[0].cell_count):
        for n in mesh.cell(0, i).nodes():
            seen[n.id] = n
    return list(seen.values())


@pytest.mark.parametrize("young", [15.0, 2.1e11])
def test_a_rigid_translation_converges_at_once(young):
    """A step that moves the body without straining it (issue 51): the
    residual is round-off against a reference that is round-off too. The
    round-off floor lets the step converge at once — whatever the modulus, 15
    or steel. The body follows the bottom edge rigidly, and the supports
    carry nothing."""
    move = 0.015
    data, mesh = _translated_square(young, move)
    pc.stepping.step_by_step(data)
    last = data["results"][-1]
    assert last["converged"]
    assert last["iterations"] <= 2
    u = last["displacement"]
    for n in _every_node(mesh):
        assert u.value(n, "u_x") == pytest.approx(0.0, abs=1e-12)
        assert u.value(n, "u_y") == pytest.approx(move, abs=1e-12)
    assert last["behaviour"].abs().max("sigma_xx") < 1e-9 * young
    assert last["reactions"].abs().max("f_y") < 1e-9 * young


def test_a_translated_and_stretched_bar_keeps_its_stress():
    """Issue 51 beyond the pure translation: F_ref divides the work by the
    largest displacement, translation included, so a bar translated by 1 and
    stretched by 1e-6 fails the same way. The round-off floor lets it
    converge, and the stress is E·1e-6 — the translation strains nothing."""
    young, eps, length = 2.1e11, 1e-6, 1.0
    _mesh, fes, node = _strip(nx=4, ny=1, length=length)
    solid = pc.model.elasticity(fes, "plane_stress")
    left = [node(0, j) for j in range(2)]
    right = [node(4, j) for j in range(2)]
    bottom = [node(i, 0) for i in range(5)]
    pull_left, support_left = _fix(solid, left, "u_x")
    pull_right, support_right = _fix(solid, right, "u_x")
    hold = _fix(solid, bottom, "u_y")[0]
    model = solid | pull_left | pull_right | hold
    materials = pc.element_field.material_field(model, [("E", young), ("nu", NU)])
    stretch = pc.Evolution(
        [
            (
                0.0,
                _on(support_left, "imposed", 0.0) | _on(support_right, "imposed", 0.0),
            ),
            (
                1.0,
                _on(support_left, "imposed", 1.0)
                | _on(support_right, "imposed", 1.0 + eps * length),
            ),
        ],
        abscissa_type="t",
    )
    data = {
        "model": model,
        "times": [0.0, 1.0],
        "materials": materials,
        "loads": stretch,
    }
    pc.stepping.step_by_step(data)
    last = data["results"][-1]
    assert last["converged"]
    stress = young * eps
    assert last["behaviour"].max("sigma_xx") == pytest.approx(stress, rel=1e-6)
    assert last["behaviour"].min("sigma_xx") == pytest.approx(stress, rel=1e-6)


def test_a_beam_translated_then_turned_about_its_end_keeps_no_moment():
    """A Timoshenko beam translated by 0.1, then turned by 0.05 about its
    left end: a rigid motion, for which the operator gives no force. The
    moment reference is round-off too, and the round-off floor lets both
    phases converge; the beam keeps its shape, and the supports carry no
    moment."""
    n, length = 10, 1.0
    c = pc.Coords(1)
    nodes = [c.add_node([i * length / n]) for i in range(n + 1)]
    mesh = pc.Mesh(c, "SEG2")
    for i in range(n):
        mesh.unit().add_cell([nodes[i], nodes[i + 1]])
    fes = pc.FiniteElementSpace(mesh, interpolation="MODEL_EMBEDDED")
    beam = pc.model.timoshenko(fes)
    hold_w = _fix(beam, nodes, "w")[0]
    hold_t = _fix(beam, nodes, "theta")[0]
    model = beam | hold_w | hold_t
    materials = pc.element_field.material_field(
        model, [("E", 1.0), ("I", 1.0), ("G", 30.0), ("A_s", 1.0)]
    )
    shift, turn = 0.1, 0.05

    def at(t):
        if t <= 0.5:
            w = [(node, shift * t / 0.5) for node in nodes]
            theta = [(node, 0.0) for node in nodes]
        else:
            reached = (t - 0.5) / 0.5
            w = [(node, shift + turn * reached * node.position()[0]) for node in nodes]
            theta = [(node, turn * reached) for node in nodes]
        return hold_w.constraint_rhs(w) | hold_t.constraint_rhs(theta)

    data = {
        "model": model,
        "times": [0.0, 0.5, 1.0],
        "materials": materials,
        "loads": pc.Evolution([(t, at(t)) for t in (0.0, 0.5, 1.0)], abscissa_type="t"),
    }
    pc.stepping.step_by_step(data)
    last = data["results"][-1]
    assert last["converged"]
    assert all(record["iterations"] <= 2 for record in data["results"][1:])
    u = last["displacement"]
    for node in nodes:
        x = node.position()[0]
        assert u.value(node, "w") == pytest.approx(shift + turn * x, abs=1e-12)
        assert u.value(node, "theta") == pytest.approx(turn, abs=1e-12)
    assert last["reactions"].abs().max("m_theta") < 1e-9
    assert last["reactions"].abs().max("f_w") < 1e-9


def test_variables_cannot_carry_T_beside_a_thermal_model():
    _mesh, fes, node = _strip()
    thermal = pc.model.heat_conduction(fes)
    solid = pc.model.elasticity(fes, "plane_stress")
    model = thermal | solid | _fix(solid, [node(0, 0)], "u_x")[0]
    data = {
        "model": model,
        "times": [0.0, 1.0],
        "materials": pc.element_field.material_field(
            model, [("k", 1.0), ("E", E), ("nu", NU)]
        ),
        "variables": pc.ElementField(fes, [("T", 100.0)]),
    }
    with pytest.raises(ValueError, match="`variables` carries T"):
        pc.stepping.step_by_step(data)
