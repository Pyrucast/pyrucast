"""char_constant — a hollow cylinder expands under an imposed temperature given in two ways, QUA4.

Problem: a hollow cylinder at 25 °C, free to expand, has its lower edge brought to 100 °C.
The heat climbs through it, and the thermal and mechanical computations are chained step
by step, in large displacements. The imposed temperature is constant in time. It is given
first as a mere field, then as an evolution that holds the same field at both ends.
Reference: both computations give the same stresses; once the cylinder is at 100 °C
throughout, it has no stress and has grown by 1 + α·75 in every direction.

Mesh and times: the `.dgibi` file's — 5 × 20 QUA4 in axisymmetry, one step of 1 s, then
steps of 2e4 s up to 1e6 s.

Running::

    python validation/15_thermo_mechanics/char_constant/run.py
"""

import os

import pyrucast as pc

R_IN, R_OUT, HEIGHT = 1.0, 1.5, 2.0  # m
NR, NZ = 5, 20  # cells along r and z
K, RHO, CP = 50.0, 7500.0, 400.0  # W/m/K, kg/m³, J/kg/K
E, NU, ALPHA = 200e9, 0.3, 1e-5  # Pa, -, 1/K
T_START, T_HOT = 25.0, 100.0  # °C
T_END, STEP = 1e6, 2e4  # s
TIMES = [0.0, 1.0] + [STEP * i for i in range(1, 51)]
T_READ = 1e5  # s, an instant when the heat is still climbing


def main(out: str | None = None) -> dict[str, float]:
    # x is the radius r, y the axis z.
    coords = pc.Coords.axisymmetric()
    bottom = pc.mesh.line(
        coords.add_node([R_IN, 0.0]), coords.add_node([R_OUT, 0.0]), NR
    )
    wall = pc.mesh.extrude(bottom, [0.0, HEIGHT], NZ)
    corner = wall.nearest_node([R_OUT, HEIGHT])
    top = wall.nearest_node([1.3, HEIGHT])
    middle = wall.nearest_node([1.2, HEIGHT / 2.0])

    fes = pc.FiniteElementSpace(wall)
    conduction = pc.model.heat_conduction(fes)
    solid = pc.model.elasticity(fes, "axisymmetric", strain_measure="hencky")
    hot = pc.model.dirichlet(bottom, conduction, "T")
    model = conduction | solid | hot | pc.model.dirichlet(bottom, solid, "u_y")
    materials = pc.element_field.material_field(
        model,
        [("k", K), ("rho", RHO), ("cp", CP), ("E", E), ("nu", NU), ("alpha", ALPHA)],
    )
    imposed = pc.NodeField(hot.multiplier_mesh(), ["imposed"]) + T_HOT
    loads = {
        "constant": imposed,
        "evolution": pc.Evolution(
            [(0.0, imposed), (T_END, imposed)], abscissa_type="t"
        ),
    }

    results = {}
    lowest, highest = {}, {}  # of all the stress components, at each instant
    for name, load in loads.items():
        data = {
            "model": model,
            "times": TIMES,
            "materials": materials,
            "loads": load,
            "initial": {"temperature": pc.NodeField(wall, ["T"]) + T_START},
            "t_ref": T_START,
        }
        pc.stepping.step_by_step(data)
        results[name] = data["results"]
        lowest[name], highest[name] = [], []
        for record in data["results"]:
            gradient = pc.element_field.deformation(
                record["displacement"], fes, "gradient"
            )
            stress = pc.element_field.stress_measure(
                record["behaviour"], gradient, "cauchy"
            )
            lowest[name].append(stress.min())
            highest[name].append(stress.max())

    gaps = [
        abs(a - b)
        for extremes in (lowest, highest)
        for a, b in zip(extremes["constant"], extremes["evolution"], strict=True)
    ]
    records = results["constant"]
    climbing = records[TIMES.index(T_READ)]["temperature"]
    displacement = records[-1]["displacement"]

    if out:
        curves = pc.Evolution.empty()
        for extremes in (lowest, highest):
            points = zip(TIMES, extremes["constant"], strict=True)
            curves = curves | pc.SubEvolution([(1e-5 * t, 1e-6 * s) for t, s in points])
        curves.plot(
            x_label="t (1e5 s)",
            y_label="stress (MPa)",
            title="char_constant — smallest (zone 0) and largest (zone 1) stress component",
            save=os.path.join(out, "stresses.svg"),
        )
    return {
        "gap_loads": max(gaps),
        "stress_end": max(abs(lowest["constant"][-1]), abs(highest["constant"][-1])),
        "ur_end": displacement.value(corner, "u_x"),
        "uz_end": displacement.value(corner, "u_y"),
        "T_top": climbing.value(top, "T"),
        "T_middle": climbing.value(middle, "T"),
        "stress_min_1s": 1e-6 * lowest["constant"][1],
        "stress_max_1s": 1e-6 * highest["constant"][1],
    }


if __name__ == "__main__":
    print(main("."))
