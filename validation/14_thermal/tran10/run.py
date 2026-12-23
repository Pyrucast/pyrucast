"""tran10 — the wall of tran8 (NAFEMS T3) with the non-linear procedure.

Problem: a wall 0.1 m thick, initially at 0 °C, has one face held at 0 °C while
the other follows T = 100·sin(π·t/40). Reference: the temperature 0.02 m from
the heated face at t = 32 s, 36.6 °C.
The problem is linear: the non-linear procedure must give the result of tran8.

Mesh and times: the `.dgibi` file's — 10 QUA4 through the wall, one step per second.

Running::

    python validation/14_thermal/tran10/run.py
"""

import math
import os

import pyrucast as pc

THICKNESS, HEIGHT = 0.1, 0.01
RHO, K, C = 7200.0, 35.0, 440.5
X_READ, T_END = 0.08, 32
N = 10


def main(out: str | None = None) -> dict[str, float]:
    coords = pc.Coords(2)
    a = coords.add_node([0.0, 0.0])
    b = coords.add_node([THICKNESS, 0.0])
    wall = pc.mesh.extrude(pc.mesh.line(a, b, N), [0.0, HEIGHT], 1)
    cold_face = pc.mesh.points_on_plane(wall, [0.0, 0.0], [1.0, 0.0])
    hot_face = pc.mesh.points_on_plane(wall, [THICKNESS, 0.0], [1.0, 0.0])
    point = wall.nearest_node([X_READ, 0.0])

    conduction = pc.model.heat_conduction(pc.FiniteElementSpace(wall))
    cold = pc.model.dirichlet(cold_face, conduction, "T")
    hot = pc.model.dirichlet(hot_face, conduction, "T")
    model = conduction | cold | hot
    materials = pc.element_field.material_field(
        model, [("k", K), ("rho", RHO), ("cp", C)]
    )
    times = [float(t) for t in range(T_END + 1)]
    unit = pc.NodeField(hot.multiplier_mesh(), ["imposed"]) + 1.0
    imposed = pc.Evolution(
        [(t, unit * (100.0 * math.sin(math.pi * t / 40.0))) for t in times],
        abscissa_type="t",
    )
    data = {
        "model": model,
        "times": times,
        "materials": materials,
        "loads": imposed,
        "initial": {"temperature": pc.NodeField(wall, ["T"])},
        "heat_scheme": "nonlinear",
    }
    pc.stepping.step_by_step(data)
    temperature = data["results"][-1]["temperature"]

    if out:
        wall.plot(
            title="tran10 — T at t = 32 s (°C)",
            field=temperature,
            component="T",
            cmap="viridis",
            save=os.path.join(out, "T.svg"),
        )
    return {"T_C": temperature.value(point, "T")}


if __name__ == "__main__":
    print(main("."))
