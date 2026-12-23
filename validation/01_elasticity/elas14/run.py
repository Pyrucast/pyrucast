"""elas14 — cantilever plate under an end load, from thick to thin.

Problem: a plate 10 long and 1 wide, clamped at one end, carries two forces of
500 at the corners of the other end. The thickness h goes from 10 down to
0.158 (L/h from 1 to 63). The deflection of the loaded corner is divided by the
beam theory's, bending plus shear: 2F·L³/3EI + 1.2·(2F/bh)·L/G. Two elements are
compared: a shell with transverse shear and a Kirchhoff shell without.

Mesh: the `.dgibi` file's — 4 blocks 2.5 long, each cut into 4 TRI3 around its centre.

Running::

    python validation/01_elasticity/elas14/run.py
"""

import math

import pyrucast as pc

LENGTH, WIDTH = 10.0, 1.0
FORCE = 500.0  # on each of the two corners
E, NU = 1.2e6, 0.0
N_BLOCKS = 4
N_THICKNESS = 10  # L/h = 100^(i/10), i = 0 … 9


def deflection(plate, clamped, loaded, formulation: str, h: float) -> float:
    shell = pc.model.shell(pc.FiniteElementSpace(plate), formulation)
    model = shell
    for variable in shell.primal_vars():
        model = model | pc.model.dirichlet(clamped, shell, variable)
    materials = pc.element_field.material_field(model, [("E", E), ("nu", NU), ("h", h)])
    load = pc.NodeField(pc.mesh.poi1_from_nodes(loaded), ["f_z"])
    for node in loaded:
        load[0].set_value(node, "f_z", FORCE)
    u = pc.solver.solve(pc.matrix.stiffness(model, materials), load)
    return u.value(loaded[0], "u_z")


def main(out: str | None = None) -> dict[str, float]:
    coords = pc.Coords(3)
    size = LENGTH / N_BLOCKS
    low = [coords.add_node([size * i, 0.0, 0.0]) for i in range(N_BLOCKS + 1)]
    high = [coords.add_node([size * i, WIDTH, 0.0]) for i in range(N_BLOCKS + 1)]
    plate = pc.Mesh(coords, "TRI3")
    for i in range(N_BLOCKS):
        centre = coords.add_node([size * (i + 0.5), WIDTH / 2.0, 0.0])
        plate[0].add_cell([low[i], low[i + 1], centre])
        plate[0].add_cell([low[i + 1], high[i + 1], centre])
        plate[0].add_cell([high[i + 1], high[i], centre])
        plate[0].add_cell([high[i], low[i], centre])
    clamped = pc.mesh.poi1_from_nodes([low[0], high[0]])
    loaded = [low[-1], high[-1]]

    ratios = {"thick": [], "kirchhoff": []}
    for i in range(N_THICKNESS):
        h = LENGTH / math.exp(i * math.log(100.0) / N_THICKNESS)
        bending = 2.0 * FORCE * LENGTH**3 / (3.0 * E * WIDTH * h**3 / 12.0)
        shear = 1.2 * 2.0 * FORCE / (WIDTH * h) / (E / 2.0) * LENGTH
        for formulation, values in ratios.items():
            w = deflection(plate, clamped, loaded, formulation, h)
            values.append(w / (bending + shear))

    thick, thin = ratios["thick"], ratios["kirchhoff"]
    return {
        "mean_gap": sum(abs(1.0 - r) for r in thick) / N_THICKNESS,
        "thick_1": thick[0],
        "thick_10": thick[5],
        "thick_63": thick[9],
        "thin_1": thin[0],
        "thin_10": thin[5],
        "thin_63": thin[9],
    }


if __name__ == "__main__":
    print(main("."))
