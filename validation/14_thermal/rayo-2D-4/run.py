"""rayo-2D-4 — cooling of an infinite plate by convection and radiation.

Problem: a plate of half-thickness L = 1, initially at 273 K, cools towards a
medium at 0 K by convection (Biot number 0.2) and by radiation (black body,
σ·T₀³·L/k = 1). Its middle is insulated. Reference (Haji-Sheikh and Sparrow):
the surface temperature over the initial one at the reduced times 1 to 10, by a
Monte-Carlo method.

Mesh and times: the `.dgibi` file's — 26 QUA4 through the half-thickness, whose
widths shrink from 0.1 to 0.01 towards the surface in a constant ratio.

Running::

    python validation/14_thermal/rayo-2D-4/run.py
"""

import itertools
import os

import pyrucast as pc

LENGTH, HEIGHT = 1.0, 0.1
SIGMA = 5.673e-8  # the `.dgibi` file's Stefan-Boltzmann constant
T_START, T_EXT = 273.0, 0.0
K = SIGMA * T_START**3 * LENGTH
BIOT, EMISSIVITY = 0.2, 1.0
N = 26
RATIO = 0.9139589210853819  # width of a cell over that of the cell before it
READ_AT = range(1, 11)

# The `.dgibi` file's times: (step, last time) of each range.
RANGES = [(2e-4, 0.001), (5e-4, 0.01), (0.005, 0.1), (0.05, 1.0), (0.2, 10.0)]


def main(out: str | None = None) -> dict[str, float]:
    coords = pc.Coords(2)
    nodes = [
        coords.add_node([LENGTH * (1.0 - RATIO**i) / (1.0 - RATIO**N), 0.0])
        for i in range(N + 1)
    ]
    width = pc.Mesh(coords, "SEG2")
    for a, b in itertools.pairwise(nodes):
        width.unit().add_cell([a, b])
    plate = pc.mesh.extrude(width, [0.0, HEIGHT], 1)
    surface = pc.mesh.elements_on(
        pc.mesh.border(plate),
        pc.mesh.points_on_plane(plate, [LENGTH, 0.0], [1.0, 0.0]),
    )

    conduction = pc.model.heat_conduction(pc.FiniteElementSpace(plate))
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
            ("h_T", BIOT * K / LENGTH),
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
        "initial": {"temperature": pc.NodeField(plate, ["T"]) + T_START},
        "heat_scheme": "dupont",
    }
    pc.stepping.step_by_step(data)

    values = {}
    for t in READ_AT:
        record = min(data["results"], key=lambda r, t=t: abs(r["time"] - t))
        values[f"phi_{t}"] = record["temperature"].value(nodes[-1], "T") / T_START

    if out:
        plate.plot(
            title="rayo-2D-4 — T at t = 10 (K)",
            field=data["results"][-1]["temperature"],
            component="T",
            cmap="viridis",
            save=os.path.join(out, "T.svg"),
        )
    return values


if __name__ == "__main__":
    print(main("."))
