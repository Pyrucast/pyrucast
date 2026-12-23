"""tran14 — the wall of tran12 (NAFEMS T3) in TRI6, by Dupont's scheme.

Problem: a wall 0.1 m thick, initially at 0 °C, has one face held at 0 °C while
the other follows T = 100·sin(π·t/40). Reference: the temperature 0.02 m from
the heated face at t = 32 s, 36.6 °C.
The conductivity and the heat capacity are shared between two conduction models
on the same mesh: their matrices add up to those of tran8.

Mesh and times: the `.dgibi` file's — 10 cells through the wall, each cut into two
TRI6 along alternating diagonals, one step per second, by Dupont's scheme.

Running::

    python validation/14_thermal/tran14/run.py
"""

import math
import os

import pyrucast as pc

THICKNESS, HEIGHT = 0.1, 0.01
RHO = 7200.0
K_1, C_1 = 20.0, 240.5
K_2, C_2 = 15.0, 200.0
X_READ, T_END = 0.08, 32
N = 10


def main(out: str | None = None) -> dict[str, float]:
    coords = pc.Coords(2)
    a = coords.add_node([0.0, 0.0])
    b = coords.add_node([THICKNESS, 0.0])
    cells = pc.mesh.extrude(pc.mesh.line(a, b, N), [0.0, HEIGHT], 1)
    wall = pc.mesh.convert(pc.mesh.to_quadratic(cells), "TRI6", alternate=True)
    cold_face = pc.mesh.points_on_plane(wall, [0.0, 0.0], [1.0, 0.0])
    hot_face = pc.mesh.points_on_plane(wall, [THICKNESS, 0.0], [1.0, 0.0])
    point = wall.nearest_node([X_READ, 0.0])

    # One finite element space per model: each finds its own material there.
    conduction_1 = pc.model.heat_conduction(pc.FiniteElementSpace(wall))
    conduction_2 = pc.model.heat_conduction(pc.FiniteElementSpace(wall))
    conduction = conduction_1 | conduction_2
    cold = pc.model.dirichlet(cold_face, conduction, "T")
    hot = pc.model.dirichlet(hot_face, conduction, "T")
    materials = pc.element_field.material_field(
        conduction_1, [("k", K_1), ("rho", RHO), ("cp", C_1)]
    ) | pc.element_field.material_field(
        conduction_2, [("k", K_2), ("rho", RHO), ("cp", C_2)]
    )
    times = [float(t) for t in range(T_END + 1)]
    unit = pc.NodeField(hot.multiplier_mesh(), ["imposed"]) + 1.0
    imposed = pc.Evolution(
        [(t, unit * (100.0 * math.sin(math.pi * t / 40.0))) for t in times],
        abscissa_type="t",
    )
    data = {
        "model": conduction | cold | hot,
        "times": times,
        "materials": materials,
        "loads": imposed,
        "initial": {"temperature": pc.NodeField(wall, ["T"])},
        "heat_scheme": "dupont",
    }
    pc.stepping.step_by_step(data)
    temperature = data["results"][-1]["temperature"]
    reactions = data["results"][-1]["reactions"]

    if out:
        wall.plot(
            title="tran14 — T at t = 32 s (°C)",
            field=temperature,
            component="T",
            cmap="viridis",
            save=os.path.join(out, "T.svg"),
        )
    return {
        "T_C": temperature.value(point, "T"),
        "q_B": pc.node_field.restrict(reactions, hot_face).sum("q"),
    }


if __name__ == "__main__":
    print(main("."))
