"""Book examples: a law compiled by MFront.

Put at module level so the excerpt the book includes shows up at column 0.
Requires ``mfront`` (TFEL >= 5.1.0), hence marked and skipped at import when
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
noeuds = [c.add_node(p) for p in ([0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0])]
maillage = pyrucast.Mesh(c, "QUA4")
maillage.unit().add_cell(noeuds)
fes = pyrucast.FiniteElementSpace(maillage)

modele = pyrucast.model.mfront(
    fes, "plane_strain", "src/libBehaviour.so", "LinearHardening"
)
materiaux = pyrucast.element_field.material_field(
    modele,
    [
        ("YoungModulus", 200e3),
        ("PoissonRatio", 0.3),
        ("YieldStrength", 200.0),
        ("HardeningSlope", 5e3),
        ("Temperature", 293.15),  # read by every MFront law
    ],
)
u = pyrucast.NodeField(maillage.deduplicate(), ["u_x", "u_y"])
for noeud in noeuds[1:3]:
    u[0].set_value(noeud, "u_x", 5e-3)  # ε_xx = 0.005

eps = modele.strain(u, materiaux)
repos = modele.initial_state(materiaux)
etat = modele.integrate_behavior(repos, eps, materiaux, dt=1.0)
print(etat.components()[-2:])  # ['EquivalentPlasticStrain', 'Temperature']
print(etat.max("EquivalentPlasticStrain") > 0.0)  # True: the law has yielded
Kt = modele.tangent_matrix(repos, eps, materiaux, dt=1.0)
# ANCHOR_END: model-mfront

assert etat.components()[-2:] == ["EquivalentPlasticStrain", "Temperature"]
assert etat.max("EquivalentPlasticStrain") > 0.0

# ── The temperature of the two ends of the step ─────────────────────────────

# ANCHOR: mfront_temperature
modele = pyrucast.model.mfront(
    fes, "plane_strain", "src/libBehaviour.so", "ThermalExpansion"
)


def materiaux_a(temperature):
    return pyrucast.element_field.material_field(
        modele,
        [("YoungModulus", 200e3), ("PoissonRatio", 0.3), ("Temperature", temperature)],
    )


u_nul = pyrucast.NodeField(maillage.deduplicate(), ["u_x", "u_y"])
eps = modele.strain(u_nul, materiaux_a(293.15))  # clamped: no strain at all
etat = modele.initial_state(materiaux_a(293.15))  # writes 293.15
etat = modele.integrate_behavior(etat, eps, materiaux_a(400.0), dt=1.0)  # 293.15 → 400
etat = modele.integrate_behavior(etat, eps, materiaux_a(500.0), dt=1.0)  # 400 → 500
print(etat.max("Temperature"))  # 500.0
print(round(etat.max("sigma_xx"), 1))  # −E α ΔT/(1 − 2ν) = -1034.2
# ANCHOR_END: mfront_temperature

assert etat.max("Temperature") == 500.0
assert abs(etat.max("sigma_xx") + 200e3 * 1e-5 * 206.85 / 0.4) < 1e-6

# ── In the step-by-step ─────────────────────────────────────────────────────

# ANCHOR: mfront_celsius
kelvin = pyrucast.Evolution(
    [(0.0, 273.15), (1000.0, 1273.15)],  # T in °C → Temperature in K
    abscissa_type="T",
    ordinate_type="Temperature",
    out_of_range="extrapolate",
)
donnees = {
    "model": modele
    | pyrucast.model.dirichlet(maillage, modele, "u_x")
    | pyrucast.model.dirichlet(maillage, modele, "u_y"),
    "times": [0.0, 1.0, 2.0],
    "materials": pyrucast.element_field.material_field(
        modele, [("YoungModulus", 200e3), ("PoissonRatio", 0.3)]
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
pyrucast.stepping.step_by_step(donnees)
dernier = donnees["results"][-1]["behaviour"]
print(dernier.max("Temperature"))  # 493.15
# ANCHOR_END: mfront_celsius

assert abs(dernier.max("Temperature") - 493.15) < 1e-9
assert abs(dernier.max("sigma_xx") + 200e3 * 1e-5 * 200.0 / 0.4) < 1e-6

os.chdir(_CWD)
