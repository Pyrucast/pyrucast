"""gurson — uniform dilation of a cube of porous metal, Gurson's law.

Problem: a brick 1 × 1 × 0.5 of porous metal (porosity 3e-4) is stretched by the
same strain t in the three directions, up to t = 10, in small displacements. The
stress is the same in all directions, so the yield surface gives the mean stress
from the porosity alone: 1.5 σ_m / SBAR = −ln f.
Reference: the exact solution of the law. The porosity grows with the plastic change
of volume θ_p, 1 − f = (1 − f_0) exp(−θ_p), and the total change of volume is
3 t = θ_p + σ_m / K.

Mesh: the `.dgibi` file's — one HEX8. Each of its ten steps is cut into smaller ones.

Running::

    python validation/03_plasticity/gurson/run.py
"""

import math
import os

import pyrucast as pc

K = 139.7e9  # bulk modulus
G = 46.6e9  # shear modulus
SIGY = 2.6e8  # yield stress of the material without voids
SBAR = 3.0e8  # yield stress in the pressure term of the surface
F_0 = 3.0e-4  # initial porosity
SIZES = {"x": 1.0, "y": 1.0, "z": 0.5}

E = 9.0 * K * G / (3.0 * K + G)
NU = (3.0 * K - 2.0 * G) / (6.0 * K + 2.0 * G)

# The file's instants are 1, 2, …, 10. The first step holds the elastic part, the peak
# and most of the fall of the stress: it is cut finer than the others.
FIRST, OTHERS = 1000, 50
TIMES = [i / FIRST for i in range(FIRST)]
TIMES += [1.0 + i / OTHERS for i in range(9 * OTHERS + 1)]
CHECKED = {1: FIRST, 2: FIRST + OTHERS, 10: FIRST + 9 * OTHERS}


def main(out: str | None = None) -> dict[str, float]:
    coords = pc.Coords(3)
    a = coords.add_node([0.0, 0.0, 0.0])
    b = coords.add_node([0.0, SIZES["y"], 0.0])
    face = pc.mesh.extrude(pc.mesh.line(a, b, 1), [0.0, 0.0, SIZES["z"]], 1)
    cube = pc.mesh.extrude(face, [SIZES["x"], 0.0, 0.0], 1)

    law = pc.model.gurson(pc.FiniteElementSpace(cube), "full_3d")
    normals = {"x": [1.0, 0.0, 0.0], "y": [0.0, 1.0, 0.0], "z": [0.0, 0.0, 1.0]}
    model = law
    pulls = []
    for axis, normal in normals.items():
        size = SIZES[axis]
        held = pc.mesh.points_on_plane(cube, [0.0, 0.0, 0.0], normal)
        pulled = pc.mesh.points_on_plane(cube, [size * n for n in normal], normal)
        pull = pc.model.dirichlet(pulled, law, f"u_{axis}")
        model = model | pc.model.dirichlet(held, law, f"u_{axis}") | pull
        pulls.append(pc.NodeField(pull.multiplier_mesh(), ["imposed"]) + size)
    unit = pulls[0] | pulls[1] | pulls[2]

    # `q_2` puts SBAR in the pressure term, where the law has `sigma_y`; the critical
    # and failure porosities at 1 remove the coalescence of the voids.
    materials = pc.element_field.material_field(
        model,
        [
            ("E", E),
            ("nu", NU),
            ("sigma_y", SIGY),
            ("q_1", 1.0),
            ("q_2", SIGY / SBAR),
            ("q_3", 1.0),
            ("f_0", F_0),
            ("f_c", 1.0),
            ("f_f", 1.0),
        ],
    )
    data = {
        "model": model,
        "times": TIMES,
        "materials": materials,
        "loads": pc.Evolution(
            [(0.0, unit * 0.0), (10.0, unit * 10.0)], abscissa_type="t"
        ),
    }
    pc.stepping.step_by_step(data)

    states = [record["behaviour"][0] for record in data["results"]]
    stresses = [
        sum(state.value(0, 0, f"sigma_{ii}") for ii in ("xx", "yy", "zz")) / 3.0
        for state in states
    ]

    values = {}
    for t in (1, 10):
        state = states[CHECKED[t]]
        log_porosity = math.log(state.value(0, 0, "porosity"))
        plastic = sum(state.value(0, 0, f"eps_p_{ii}") for ii in ("xx", "yy", "zz"))
        elastic = K * (3.0 * t - plastic)
        values[f"gap_{t}"] = -1.5 * stresses[CHECKED[t]] / SBAR - log_porosity
        values[f"gap_elastic_{t}"] = -1.5 * elastic / SBAR - log_porosity
    for t in (1, 2):
        values[f"porosity_{t}"] = states[CHECKED[t]].value(0, 0, "porosity")
        values[f"sigma_m_{t}"] = stresses[CHECKED[t]] * 1e-6

    if out:
        # The computed points, evenly spread along the logarithmic axis.
        computed = []
        for t, sigma in zip(TIMES[1:], stresses[1:], strict=True):
            x = math.log10(3.0 * t)
            if not computed or x > computed[-1][0] + 0.03:
                computed.append((x, sigma * 1e-6))
        # The exact curve of Cast3M's law once the voids grow, where 1 + 3 t is the
        # volume: exp(θ_p) times a small elastic part.
        castem = []
        for i in range(110):
            theta_p = 10.0 ** (-2.2 + 0.025 * i)
            solid = (1.0 - F_0) * math.exp(-theta_p)
            sigma = -SBAR / 1.5 * math.log1p(-solid)
            volume = math.exp(theta_p) * (1.0 + sigma / (solid * K))
            castem.append((math.log10(volume - 1.0), sigma * 1e-6))
        curves = pc.SubEvolution(computed) | pc.SubEvolution(castem)
        curves.plot(
            x_label="log10 of the change of volume tr ε",
            y_label="mean stress (MPa)",
            title="gurson — pyrucast (zone 0) and exact curve of Cast3M's law (zone 1)",
            save=os.path.join(out, "curves.svg"),
        )
    return values


if __name__ == "__main__":
    print(main("."))
