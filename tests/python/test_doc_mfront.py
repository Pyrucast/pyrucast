"""Book examples: a law compiled by MFront.

Put at module level so the excerpt the book includes shows up at column 0.
Requires ``mfront`` (TFEL >= 5.2.0), hence marked and skipped at import when
it is missing.
"""

import os
import pathlib
import shutil
import subprocess
import tempfile

import pytest

pytestmark = pytest.mark.mfront
if shutil.which("mfront") is None:
    pytest.skip("mfront is not installed", allow_module_level=True)

_LAWS = pathlib.Path(__file__).parent / "mfront"
_TMP = tempfile.TemporaryDirectory()
_CWD = os.getcwd()
os.chdir(_TMP.name)
subprocess.run(
    [
        "mfront",
        "--obuild",
        "--interface=generic",
        _LAWS / "LinearHardening.mfront",
        _LAWS / "ThermalExpansion.mfront",
    ],
    check=True,
    capture_output=True,
)

# ANCHOR: model-mfront
import pyrucast

c = pyrucast.Coords(2)
nodes = [c.add_node(p) for p in ([0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0])]
mesh = pyrucast.Mesh(c, "QUA4")
mesh.unit().add_cell(nodes)
fes = pyrucast.FiniteElementSpace(mesh)

law = pyrucast.model.mfront(
    fes, "plane_strain", "src/libBehaviour.so", "LinearHardening"
)
materials = pyrucast.element_field.material_field(
    law,
    [
        ("YoungModulus", 200e3),
        ("PoissonRatio", 0.3),
        ("YieldStrength", 200.0),
        ("HardeningSlope", 5e3),
        ("Temperature", 293.15),  # read by every MFront law
    ],
)
x = pyrucast.node_field.positions(mesh.deduplicate(), ["X"])
u = (5e-3 * x).rename_component("X", "u_x")  # ε_xx = 0.005
u = u | pyrucast.NodeField(mesh.deduplicate(), ["u_y"])

eps = law.strain(u, materials)
rest = law.initial_state(materials)
state = law.integrate_behavior(rest, eps, materials, dt=1.0)
print(state.components()[-2:])  # ['EquivalentPlasticStrain', 'Temperature']
print(state.max("EquivalentPlasticStrain") > 0.0)  # True: the law has yielded
Kt = law.tangent_matrix(rest, eps, materials, dt=1.0)
# ANCHOR_END: model-mfront

assert state.components()[-2:] == ["EquivalentPlasticStrain", "Temperature"]
assert state.max("EquivalentPlasticStrain") > 0.0

# ── The temperature of the two ends of the step ─────────────────────────────

# ANCHOR: mfront_temperature
law = pyrucast.model.mfront(
    fes, "plane_strain", "src/libBehaviour.so", "ThermalExpansion"
)


def materials_at(temperature):
    return pyrucast.element_field.material_field(
        law,
        [("YoungModulus", 200e3), ("PoissonRatio", 0.3), ("Temperature", temperature)],
    )


u_zero = pyrucast.NodeField(mesh.deduplicate(), ["u_x", "u_y"])
eps = law.strain(u_zero, materials_at(293.15))  # clamped: no strain at all
state = law.initial_state(materials_at(293.15))  # writes 293.15
state = law.integrate_behavior(state, eps, materials_at(400.0), dt=1.0)  # 293.15 → 400
state = law.integrate_behavior(state, eps, materials_at(500.0), dt=1.0)  # 400 → 500
print(state.max("Temperature"))  # 500.0
print(round(state.max("sigma_xx"), 1))  # −E α ΔT/(1 − 2ν) = -1034.2
# ANCHOR_END: mfront_temperature

assert state.max("Temperature") == 500.0
assert abs(state.max("sigma_xx") + 200e3 * 1e-5 * 206.85 / 0.4) < 1e-6

# ── In the step-by-step ─────────────────────────────────────────────────────

# ANCHOR: mfront_celsius
kelvin = pyrucast.Evolution(
    [(0.0, 273.15), (1000.0, 1273.15)],  # T in °C → Temperature in K
    abscissa_type="T",
    ordinate_type="Temperature",
    out_of_range="extrapolate",
)
data = {
    "model": law
    | pyrucast.model.dirichlet(mesh, law, "u_x")
    | pyrucast.model.dirichlet(mesh, law, "u_y"),
    "times": [0.0, 1.0, 2.0],
    "materials": pyrucast.element_field.material_field(
        law, [("YoungModulus", 200e3), ("PoissonRatio", 0.3)]
    ),
    "material_laws": kelvin,
    "variables": pyrucast.Evolution(
        [
            (0.0, pyrucast.ElementField(fes, [("T", 20.0)])),
            (2.0, pyrucast.ElementField(fes, [("T", 220.0)])),
        ],
        abscissa_type="t",
    ),
}
pyrucast.stepping.step_by_step(data)
last = data["results"][-1]["behaviour"]
print(last.max("Temperature"))  # 493.15
# ANCHOR_END: mfront_celsius

assert abs(last.max("Temperature") - 493.15) < 1e-9
assert abs(last.max("sigma_xx") + 200e3 * 1e-5 * 200.0 / 0.4) < 1e-6

os.chdir(_CWD)
