"""rayo-axi-3 — cooling of an infinite cylinder by convection and radiation.

Problem: a solid cylinder of radius L = 1, initially at 273 K, cools towards a
medium at 0.55 times that temperature by convection (Biot number 1) and by
radiation (black body, σ·T₀³·L/k = 1). Reference (Sucec and Kumar's finite
differences, computed by the authors of the `.dgibi` file): the reduced
temperature (T − T_ext)/(T₀ − T_ext) on the axis and at the surface, at the
times 0.1 to 1.

Mesh and times: the `.dgibi` file's — one row of 26 QUA4 along the radius, in
axisymmetry, each one 0.914 times as wide as the one before, from 0.095 on the axis
to 0.010 at the surface; steps from 2e-4 to 0.2 up to t = 10.

Running::

    python validation/14_thermal/rayo-axi-3/run.py
"""

import itertools
import os

import pyrucast as pc

RADIUS, HEIGHT = 1.0, 0.1
SIGMA = 5.673e-8  # the `.dgibi` file's Stefan-Boltzmann constant
T_START = 273.0
T_EXT = 0.55 * T_START
K = SIGMA * T_START**3 * RADIUS
BIOT, EMISSIVITY = 1.0, 1.0
N = 26
RATIO = 0.9139589210853819  # width of a cell over that of the cell before it
READ_AT = (0.1, 0.2, 0.4, 1.0)

# The `.dgibi` file's times: (step, last time) of each range.
RANGES = [(2e-4, 0.001), (5e-4, 0.01), (0.005, 0.1), (0.05, 1.0), (0.2, 10.0)]

# The reference: the reduced temperature at the times 0.1, 0.2, ... 1.
# fmt: off
AXIS = [
    0.95046, 0.769248, 0.598471, 0.46495, 0.36275,
    0.284227, 0.223483, 0.176205, 0.139228, 0.110195,
]
SURFACE = [
    0.465573, 0.352181, 0.276436, 0.218669, 0.173342,
    0.137545, 0.109216, 0.0867689, 0.0689675, 0.0548392,
]
# fmt: on


def main(out: str | None = None) -> dict[str, float]:
    coords = pc.Coords.axisymmetric()
    nodes = [
        coords.add_node([RADIUS * (1.0 - RATIO**i) / (1.0 - RATIO**N), 0.0])
        for i in range(N + 1)
    ]
    radius = pc.Mesh(coords, "SEG2")
    for a, b in itertools.pairwise(nodes):
        radius.unit().add_cell([a, b])
    cylinder = pc.mesh.extrude(radius, [0.0, HEIGHT], 1)
    surface = pc.mesh.line(nodes[-1], cylinder.nearest_node([RADIUS, HEIGHT]), 1)

    conduction = pc.model.heat_conduction(pc.FiniteElementSpace(cylinder))
    side = pc.FiniteElementSpace(surface)
    model = (
        conduction
        | pc.model.boundary_transfer(side, conduction, ["T"])
        | pc.model.radiation(side, conduction)
    )
    materials = pc.element_field.material_field(
        model,
        [
            ("k", K),
            ("rho", 1.0),
            ("cp", K),
            ("h_T", BIOT * K / RADIUS),
            ("a_ext_T", T_EXT),
            ("emis", EMISSIVITY),
            ("T_inf", T_EXT),
            ("sigma", SIGMA),
        ],
    )
    times = [0.0]
    for step, last in RANGES:
        first = times[-1]
        count = round((last - first) / step)
        times += [first + step * (i + 1) for i in range(count)]
    data = {
        "model": model,
        "times": times,
        "materials": materials,
        "initial": {"temperature": pc.NodeField(cylinder, ["T"]) + T_START},
        "heat_scheme": "dupont",
    }
    pc.stepping.step_by_step(data)

    def reduced(t, node):
        record = min(data["results"], key=lambda r: abs(r["time"] - t))
        return (record["temperature"].value(node, "T") - T_EXT) / (T_START - T_EXT)

    instants = [(i + 1) / 10 for i in range(len(AXIS))]
    axis = [reduced(t, nodes[0]) for t in instants]
    skin = [reduced(t, nodes[-1]) for t in instants]
    values = {}
    for t in READ_AT:
        values[f"surface_{t}"] = skin[instants.index(t)]
        values[f"axis_{t}"] = axis[instants.index(t)]
    values["gap_max"] = max(
        abs(a - b) for a, b in zip(axis + skin, AXIS + SURFACE, strict=True)
    )

    if out:
        curves = pc.Evolution.empty()
        for ordinates in (axis, AXIS, skin, SURFACE):
            curves = curves | pc.SubEvolution(
                list(zip(instants, ordinates, strict=True))
            )
        curves.plot(
            x_label="t",
            y_label="(T − T_ext)/(T₀ − T_ext)",
            title="rayo-axi-3 — axis (zones 0, 1) and surface (2, 3): "
            "pyrucast, then the reference",
            save=os.path.join(out, "T.svg"),
        )
    return values


if __name__ == "__main__":
    print(main("."))
