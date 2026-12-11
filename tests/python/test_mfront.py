"""Laws compiled by MFront (``pyrucast.model.mfront``).

The laws of ``tests/python/mfront`` are compiled once per session; each test
confronts one with a law of pyrucast or with a closed form. Requires
``mfront`` (TFEL >= 5.1.0), hence marked and skipped when it is missing.
"""

import itertools
import math
import pathlib
import shutil
import subprocess

import pyrucast as pc
import pytest

pytestmark = pytest.mark.mfront
if shutil.which("mfront") is None:
    pytest.skip("mfront is not installed", allow_module_level=True)

E, NU = 200e3, 0.3
KINEMATICS = ["plane_stress", "plane_strain", "axisymmetric", "full_3d"]


@pytest.fixture(scope="session")
def library(tmp_path_factory):
    """The shared library of every law of ``tests/python/mfront``."""
    laws = sorted((pathlib.Path(__file__).parent / "mfront").glob("*.mfront"))
    where = tmp_path_factory.mktemp("mfront")
    command = ["mfront", "--obuild", "--interface=generic", *map(str, laws)]
    done = subprocess.run(
        command, cwd=where, capture_output=True, text=True, check=False
    )
    assert done.returncode == 0, done.stdout + done.stderr
    return str(where / "src" / "libBehaviour.so")


def _cell(kinematics):
    """One skewed cell, off the axis: its nodes and its FE space."""
    if kinematics == "full_3d":
        c, kind = pc.Coords(3), "HEX8"
        square = [(0, 0), (1, 0), (1, 1), (0, 1)]
        points = [(x + 0.2 * y, y, z + 0.1 * x) for z in (0, 1) for x, y in square]
    else:
        c = pc.Coords.axisymmetric() if kinematics == "axisymmetric" else pc.Coords(2)
        kind = "QUA4"
        points = [(1.0, 0.0), (2.0, 0.1), (2.2, 1.0), (1.1, 1.2)]
    nodes = [c.add_node([float(x) for x in p]) for p in points]
    mesh = pc.Mesh(c, kind)
    mesh.unit().add_cell(nodes)
    return nodes, pc.FiniteElementSpace(mesh)


def _displacement(nodes, fes, size):
    """A displacement of amplitude ``size`` straining every component, not
    uniformly."""
    axes = "xyz"[: len(nodes[0].position())]
    u = pc.NodeField(fes.mesh().deduplicate(), [f"u_{a}" for a in axes])
    for i, node in enumerate(nodes):
        for j, a in enumerate(axes):
            u[0].set_value(node, f"u_{a}", size * math.sin(1.0 + 2.3 * i + 1.7 * j))
    return u


def _entries(matrix, nodes):
    """Every displacement entry of ``matrix``, row by row."""
    axes = "xyz"[: len(nodes[0].position())]
    dofs = list(itertools.product(nodes, axes))
    return [[matrix.get(n, f"f_{a}", m, f"u_{b}") for m, b in dofs] for n, a in dofs]


def _assert_same_matrix(found, expected, rel):
    scale = max(abs(v) for row in expected for v in row)
    for a, b in zip(found, expected, strict=True):
        assert a == pytest.approx(b, rel=0, abs=rel * scale)


def _assert_same_components(found, expected, pairs, rel):
    """``found[a] == expected[b]`` at every Gauss point, for each ``(a, b)``."""
    scale = max(expected.abs().max(b) for _, b in pairs)
    for a, b in pairs:
        for g in range(expected[0].gauss_count):
            assert found[0].value(0, g, a) == pytest.approx(
                expected[0].value(0, g, b), rel=0, abs=rel * scale
            ), (a, g)


def _stress_names(state, prefix="sigma"):
    return [c for c in state.components() if c.startswith(f"{prefix}_")]


# ─── Small strains ──────────────────────────────────────────────────────────


@pytest.mark.parametrize("kinematics", KINEMATICS)
def test_an_mfront_elasticity_is_the_elasticity_of_pyrucast(library, kinematics):
    # The order of the components, the √2 of the shears and the hypotheses: K,
    # σ and K_t are those of `model.elasticity`, shears included.
    nodes, fes = _cell(kinematics)
    u = _displacement(nodes, fes, 1e-3)
    reference = pc.model.elasticity(fes, kinematics)
    given = pc.element_field.material_field(reference, [("E", E), ("nu", NU)])
    law = pc.model.mfront(fes, kinematics, library, "Elasticity")
    materials = pc.element_field.material_field(
        law, [("YoungModulus", E), ("PoissonRatio", NU), ("Temperature", 293.15)]
    )

    expected = _entries(reference.stiffness_matrix(given), nodes)
    stiffness = law.stiffness_matrix(materials)
    _assert_same_matrix(_entries(stiffness, nodes), expected, 1e-12)
    start, end = law.initial_state(materials), law.strain(u, materials)
    tangent = law.tangent_matrix(start, end, materials, dt=1.0)
    _assert_same_matrix(_entries(tangent, nodes), expected, 1e-12)

    stress = law.integrate_behavior(start, end, materials, dt=1.0)
    hooke = reference.integrate_behavior(
        reference.initial_state(given), reference.strain(u, given), given
    )
    names = _stress_names(hooke)
    assert _stress_names(stress) == names
    _assert_same_components(stress, hooke, [(c, c) for c in names], 1e-12)
    # The operators that read a continuum stress find it.
    mises = pc.element_field.von_mises(law, stress)
    expected_mises = pc.element_field.von_mises(reference, hooke)
    name = expected_mises.components()[0]
    _assert_same_components(mises, expected_mises, [(name, name)], 1e-12)


def _orthotropic(kinematics):
    """Nine constants and oblique axes, under the names of pyrucast then under
    those of MFront."""
    young, poisson, shear = (200e3, 90e3, 40e3), (0.3, 0.2, 0.25), (60e3, 30e3, 20e3)
    axes = {"V1X": 0.8, "V1Y": 0.6}
    if kinematics == "full_3d":
        axes |= {"V1Z": 0.5, "V2X": -0.4, "V2Y": 0.9, "V2Z": 0.1}

    def named(e, nu, g, others):
        return (
            [(f"{e}{i}", v) for i, v in zip("123", young, strict=True)]
            + [
                (f"{nu}{ij}", v)
                for ij, v in zip(("12", "23", "13"), poisson, strict=True)
            ]
            + [(f"{g}{ij}", v) for ij, v in zip(("12", "23", "13"), shear, strict=True)]
            + others
            + list(axes.items())
        )

    return (
        named("E_", "nu_", "G_", []),
        named(
            "YoungModulus", "PoissonRatio", "ShearModulus", [("Temperature", 293.15)]
        ),
    )


@pytest.mark.parametrize("kinematics", KINEMATICS)
def test_oblique_material_axes_are_those_of_pyrucast(library, kinematics):
    # The law reads the stress of the start of the step: over two steps, each
    # of the rotations is needed to find the orthotropic elasticity again.
    nodes, fes = _cell(kinematics)
    native, named = _orthotropic(kinematics)
    reference = pc.model.elasticity(fes, kinematics, "orthotropic")
    given = pc.element_field.material_field(reference, native)
    law = pc.model.mfront(fes, kinematics, library, "OrthotropicElasticity")
    materials = pc.element_field.material_field(law, named)

    expected = _entries(reference.stiffness_matrix(given), nodes)
    _assert_same_matrix(
        _entries(law.stiffness_matrix(materials), nodes), expected, 1e-12
    )
    state = law.initial_state(materials)
    for size in (1e-3, -2e-3):
        end = law.strain(_displacement(nodes, fes, size), materials)
        tangent = law.tangent_matrix(state, end, materials, dt=1.0)
        _assert_same_matrix(_entries(tangent, nodes), expected, 1e-12)
        state = law.integrate_behavior(state, end, materials, dt=1.0)
        hooke = reference.integrate_behavior(reference.initial_state(given), end, given)
        names = [(c, c) for c in _stress_names(hooke)]
        _assert_same_components(state, hooke, names, 1e-12)


@pytest.mark.parametrize("measure", ["linear", "hencky"])
def test_a_hardening_follows_the_one_of_pyrucast_through_an_unloading(library, measure):
    # Loading, further loading, unloading: the state of one step is the start
    # of the next, and the consistent tangent is that of the same scheme.
    nodes, fes = _cell("plane_strain")
    reference = pc.model.plasticity_isotropic(fes, "plane_strain", measure)
    given = pc.element_field.material_field(
        reference, [("E", E), ("nu", NU), ("sigma_y", 200.0), ("H", 5e3)]
    )
    law = pc.model.mfront(
        fes, "plane_strain", library, "LinearHardening", strain_measure=measure
    )
    materials = pc.element_field.material_field(
        law,
        [
            ("YoungModulus", E),
            ("PoissonRatio", NU),
            ("YieldStrength", 200.0),
            ("HardeningSlope", 5e3),
            ("Temperature", 293.15),
        ],
    )
    prefix = {"linear": "sigma", "hencky": "T"}[measure]
    state, expected = law.initial_state(materials), reference.initial_state(given)
    for size in (2e-3, 6e-3, 5e-3):
        end = reference.strain(_displacement(nodes, fes, size), given)
        tangent = law.tangent_matrix(state, end, materials, dt=1.0)
        expected_tangent = reference.tangent_matrix(expected, end, given)
        _assert_same_matrix(
            _entries(tangent, nodes), _entries(expected_tangent, nodes), 1e-8
        )
        state = law.integrate_behavior(state, end, materials, dt=1.0)
        expected = reference.integrate_behavior(expected, end, given)
        pairs = [(c, c) for c in _stress_names(expected, prefix)]
        _assert_same_components(state, expected, pairs, 1e-9)
        _assert_same_components(
            state, expected, [("EquivalentPlasticStrain", "p")], 1e-9
        )
    assert expected.max("p") > 1e-3


def _pulled_strip(law):
    """A plane-stress strip of one cell, held on two sides and pulled on the
    third: ``(model, support of the imposed value)``."""
    c = pc.Coords(2)
    nodes = [c.add_node(p) for p in ([0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0])]
    mesh = pc.Mesh(c, "QUA4")
    mesh.unit().add_cell(nodes)
    solid = law(pc.FiniteElementSpace(mesh))

    def held(at, variable):
        points = pc.mesh.poi1_from_nodes([nodes[i] for i in at])
        return pc.model.dirichlet(points, solid, variable)

    pull = held([1, 2], "u_x")
    model = solid | held([0, 3], "u_x") | held([0, 1], "u_y") | pull
    return solid, model, pull.multiplier_mesh()


def _imposed(support, value):
    field = pc.NodeField(support, ["imposed"])
    field[0].add_to_component("imposed", value)
    return field


def test_a_creep_relaxes_as_its_closed_form_under_a_varying_temperature(library):
    # dp/dt = A T σ³ at a fixed stretch: 1/σ² = 1/σ0² + 2 E A ∫T dt. The
    # temperature goes from 300 to 600, through the curve that gives
    # `Temperature` from `T`.
    creep, stretch, duration = 1e-14, 1e-3, 100.0
    solid, model, support = _pulled_strip(
        lambda fes: pc.model.mfront(fes, "plane_stress", library, "TemperatureCreep")
    )

    def uniform(t):
        return pc.ElementField(solid.fespace(), [("T", t)])

    loading, steps = 1e-6, 50
    data = {
        "model": model,
        "times": [0.0] + [loading + duration * i / steps for i in range(steps + 1)],
        "materials": pc.element_field.material_field(
            solid,
            [("YoungModulus", E), ("PoissonRatio", NU), ("CreepCoefficient", creep)],
        ),
        "material_laws": pc.Evolution(
            [(0.0, 0.0), (1000.0, 1000.0)],
            abscissa_type="T",
            ordinate_type="Temperature",
        ),
        "variables": pc.Evolution(
            [(0.0, uniform(300.0)), (loading + duration, uniform(600.0))],
            abscissa_type="t",
        ),
        "loads": _imposed(support, stretch),
        "tangent": True,
    }
    pc.stepping.step_by_step(data)
    for record in data["results"][1:]:
        t = record["time"] - loading
        heat = 300.0 * t + 0.5 * 300.0 * t * t / duration
        expected = ((E * stretch) ** -2 + 2.0 * E * creep * heat) ** -0.5
        assert record["behaviour"].max("sigma_xx") == pytest.approx(expected, rel=2e-4)
    assert expected < 0.75 * E * stretch


def test_a_free_dilation_builds_no_stress_from_one_step_to_the_next(library):
    # 293.15 → 400 → 500 K, the strain following α (T − 293.15): the law
    # subtracts α (T_end − T_start), and reads T_start in `start`.
    _nodes, fes = _cell("full_3d")
    law = pc.model.mfront(fes, "full_3d", library, "ThermalExpansion")

    def at(temperature):
        dilation = 1e-5 * (temperature - 293.15)
        strain = pc.ElementField(
            fes,
            [(f"eps_{c}", dilation) for c in ("xx", "yy", "zz")]
            + [(f"eps_{c}", 0.0) for c in ("yz", "xz", "xy")],
        )
        materials = pc.element_field.material_field(
            law,
            [("YoungModulus", E), ("PoissonRatio", NU), ("Temperature", temperature)],
        )
        return strain, materials

    state = law.initial_state(at(293.15)[1])
    for temperature in (400.0, 500.0):
        strain, materials = at(temperature)
        state = law.integrate_behavior(state, strain, materials, dt=1.0)
        assert state.max("Temperature") == temperature
        for name in _stress_names(state):
            assert state.abs().max(name) < 1e-9 * E, (temperature, name)
    # The dilation is the law's own: pyrucast writes none for it.
    heated = pc.ElementField(fes, [("T", 500.0)])
    assert len(pc.element_field.thermal_strain(law, heated, materials, 293.15)) == 0


def test_the_tangent_is_kept_or_symmetrised_as_asked(library):
    # A non-associated flow: its tangent is not symmetric. Either tangent leads
    # Newton to the same equilibrium.
    def run(symmetrize):
        solid, model, support = _pulled_strip(
            lambda fes: pc.model.mfront(
                fes,
                "plane_strain",
                library,
                "NonAssociated",
                symmetrize_tangent=symmetrize,
            )
        )
        materials = pc.element_field.material_field(
            solid,
            [
                ("YoungModulus", E),
                ("PoissonRatio", NU),
                ("Cohesion", 200.0),
                ("Friction", 0.2),
                ("HardeningSlope", 5e3),
                ("Temperature", 293.15),
            ],
        )
        data = {
            "model": model,
            "times": [0.0, 1.0, 2.0],
            "materials": materials,
            "loads": pc.Evolution(
                [(0.0, _imposed(support, 0.0)), (2.0, _imposed(support, 4e-3))],
                abscissa_type="t",
            ),
            "tangent": True,
        }
        pc.stepping.step_by_step(data)
        last = data["results"][-1]
        nodes = [solid.fespace().mesh().node(0, 0, i) for i in range(4)]
        end = solid.strain(_displacement(nodes, solid.fespace(), 5e-3), materials)
        rest = solid.initial_state(materials)
        tangent = solid.tangent_matrix(rest, end, materials, dt=1.0)
        return last["behaviour"], _entries(tangent, nodes)

    kept_state, kept = run(False)
    symmetrised_state, symmetrised = run(True)
    n = len(kept)
    scale = max(abs(v) for row in kept for v in row)
    skew = max(abs(kept[i][j] - kept[j][i]) for i in range(n) for j in range(n))
    assert skew > 1e-2 * scale
    half = [[0.5 * (kept[i][j] + kept[j][i]) for j in range(n)] for i in range(n)]
    _assert_same_matrix(symmetrised, half, 1e-12)

    assert kept_state.max("EquivalentPlasticStrain") > 1e-3
    pairs = [(c, c) for c in _stress_names(kept_state)]
    _assert_same_components(symmetrised_state, kept_state, pairs, 1e-5)


def test_an_archive_opens_the_library_again(library, tmp_path):
    nodes, fes = _cell("plane_strain")
    law = pc.model.mfront(
        fes, "plane_strain", library, "Elasticity", symmetrize_tangent=True
    )
    materials = pc.element_field.material_field(
        law, [("YoungModulus", E), ("PoissonRatio", NU), ("Temperature", 293.15)]
    )
    end = law.strain(_displacement(nodes, fes, 1e-3), materials)
    start = law.initial_state(materials)
    expected = law.integrate_behavior(start, end, materials, dt=1.0)

    path = str(tmp_path / "law.pyru")
    pc.save(path, {"law": law, "materials": materials, "end": end, "start": start})
    read = pc.load(path)
    again = read["law"].integrate_behavior(
        read["start"], read["end"], read["materials"], dt=1.0
    )
    names = _stress_names(expected)
    _assert_same_components(again, expected, [(c, c) for c in names], 0.0)


def test_what_pyrucast_does_not_integrate_is_refused_by_name(library):
    _nodes, fes = _cell("plane_strain")
    with pytest.raises(RuntimeError, match="NamedRho.*rho.*setEntryName"):
        pc.model.mfront(fes, "plane_strain", library, "NamedRho")
    with pytest.raises(RuntimeError, match="`gradient`.*it reads `linear`"):
        pc.model.mfront(
            fes, "plane_strain", library, "Elasticity", strain_measure="gradient"
        )
    with pytest.raises(RuntimeError, match="NeoHookean.*plane stress"):
        pc.model.mfront(
            fes, "plane_stress", library, "NeoHookean", strain_measure="gradient"
        )


# ─── Finite strains ─────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "behaviour, kinematics",
    [
        ("NeoHookean", "plane_strain"),
        ("NeoHookean", "axisymmetric"),
        ("NeoHookean", "full_3d"),
        ("OrthotropicHencky", "plane_strain"),
        ("OrthotropicHencky", "full_3d"),
    ],
)
def test_the_tangent_of_a_finite_strain_law_derives_the_internal_forces(
    library, behaviour, kinematics
):
    # K_t and K_σ, assembled on the deformed configuration, against centred
    # differences of the internal forces, written on the reference one —
    # isotropic, then on oblique material axes.
    nodes, fes = _cell(kinematics)
    law = pc.model.mfront(
        fes, kinematics, library, behaviour, strain_measure="gradient"
    )
    materials = pc.element_field.material_field(
        law,
        _orthotropic(kinematics)[1]
        if behaviour == "OrthotropicHencky"
        else [("YoungModulus", E), ("PoissonRatio", NU), ("Temperature", 293.15)],
    )
    rest = law.initial_state(materials)

    def state(u):
        end = law.strain(u, materials)
        return end, law.integrate_behavior(rest, end, materials, dt=1.0)

    axes = "xyz"[: len(nodes[0].position())]
    dofs = list(itertools.product(nodes, axes))
    u = _displacement(nodes, fes, 0.15)
    h = 1e-6
    columns = []
    for node, a in dofs:
        forces = []
        for step in (h, -h):
            moved = _displacement(nodes, fes, 0.15)
            moved[0].set_value(node, f"u_{a}", u.value(node, f"u_{a}") + step)
            forces.append(
                pc.node_field.internal_forces(law, state(moved)[1], moved, materials)
            )
        columns.append(
            [
                (forces[0].value(n, f"f_{b}") - forces[1].value(n, f"f_{b}")) / (2 * h)
                for n, b in dofs
            ]
        )
    expected = [list(row) for row in zip(*columns, strict=True)]

    end, reached = state(u)
    cauchy = pc.element_field.stress_measure(reached, end, "cauchy")
    coords = fes.mesh().coords()
    current = coords.add_config("current")
    pc.coords.displace_from(u, 0, current)
    with coords.in_config(current):
        tangent = _entries(law.tangent_matrix(rest, end, materials, dt=1.0), nodes)
        geometric = _entries(pc.matrix.geometric(law, materials, cauchy), nodes)
    found = [
        [a + b for a, b in zip(row, other, strict=True)]
        for row, other in zip(tangent, geometric, strict=True)
    ]
    _assert_same_matrix(found, expected, 1e-7)


def test_a_neo_hookean_strip_stretched_twice_pulls_as_its_closed_form(library):
    # Plane strain, free in y: P_yy = 0 gives the stretch t of the height,
    # μ (t² − 1) + λ_L ln(λ t) = 0, then P_xx = μ (λ − 1/λ) + λ_L ln(λ t)/λ.
    solid, model, support = _pulled_strip(
        lambda fes: pc.model.mfront(
            fes, "plane_strain", library, "NeoHookean", strain_measure="gradient"
        )
    )
    data = {
        "model": model,
        "times": [0.0, 0.25, 0.5, 0.75, 1.0],
        "materials": pc.element_field.material_field(
            solid, [("YoungModulus", E), ("PoissonRatio", NU), ("Temperature", 293.15)]
        ),
        "loads": pc.Evolution(
            [(0.0, _imposed(support, 0.0)), (1.0, _imposed(support, 1.0))],
            abscissa_type="t",
        ),
        "tangent": True,
        "precision": 1e-10,
    }
    pc.stepping.step_by_step(data)
    mu, lame = E / (2 * (1 + NU)), E * NU / ((1 + NU) * (1 - 2 * NU))
    for record in data["results"][1:]:
        stretch = 1.0 + record["time"]
        low, high = 0.1, 1.0
        for _ in range(60):
            t = 0.5 * (low + high)
            if mu * (t * t - 1) + lame * math.log(stretch * t) > 0:
                high = t
            else:
                low = t
        expected = mu * (stretch - 1 / stretch) + lame * math.log(stretch * t) / stretch
        stress = record["behaviour"]
        assert stress.max("P_xx") == pytest.approx(expected, rel=1e-8)
        assert stress.max("F_yy") == pytest.approx(t, rel=1e-8)
    # The size of a step is a strain: there is none to read in F.
    with pytest.raises(ValueError, match="deformation gradient"):
        pc.stepping.step_by_step({**data, "automatic": True})


def test_a_law_mfront_puts_on_hencky_is_the_one_pyrucast_puts_on_it(library):
    # The same orthotropic law, its Hencky strain computed by MFront from F or
    # read in the field `H_*`: one Cauchy stress, on oblique axes, over two
    # steps — F, then P read back at the start of the second one.
    nodes, fes = _cell("full_3d")
    _native, named = _orthotropic("full_3d")
    cauchy = []
    for behaviour, measure in (
        ("OrthotropicHencky", "gradient"),
        ("OrthotropicElasticity", "hencky"),
    ):
        law = pc.model.mfront(
            fes, "full_3d", library, behaviour, strain_measure=measure
        )
        materials = pc.element_field.material_field(law, named)
        state = law.initial_state(materials)
        for size in (0.1, 0.2):
            u = _displacement(nodes, fes, size)
            end = law.strain(u, materials)
            state = law.integrate_behavior(state, end, materials, dt=1.0)
        gradient = pc.element_field.deformation(u, fes, "gradient")
        cauchy.append(pc.element_field.stress_measure(state, gradient, "cauchy"))
    names = [(c, c) for c in _stress_names(cauchy[1])]
    _assert_same_components(cauchy[0], cauchy[1], names, 1e-10)
