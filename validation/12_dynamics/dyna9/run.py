"""dyna9 — eigenfrequencies of a cantilever rectangular plate.

Problem: a thin plate 2 long and 1 wide, clamped along one of its short sides
and free on the three others. Reference (M. V. Barton, 1951): its first four
eigenfrequencies.

Mesh: the `.dgibi` file's — 16 × 8 QUA4.

Running::

    python validation/12_dynamics/dyna9/run.py
"""

import math
import os

import pyrucast as pc

E, NU, RHO, THICKNESS = 30e6, 0.3, 7.32e-4, 0.01
LENGTH, WIDTH = 2.0, 1.0


def main(out: str | None = None) -> dict[str, float]:
    coords = pc.Coords(3)
    p0 = coords.add_node([0.0, 0.0, 0.0])
    p1 = coords.add_node([0.0, WIDTH, 0.0])
    clamped_side = pc.mesh.line(p0, p1, 8)
    plate = pc.mesh.extrude(clamped_side, [LENGTH, 0.0, 0.0], 16)
    clamped = pc.mesh.points_on_plane(plate, [0.0, 0.0, 0.0], [1.0, 0.0, 0.0])

    shell = pc.model.shell(pc.FiniteElementSpace(plate), "thick")
    model = shell
    for variable in shell.primal_vars():
        model = model | pc.model.dirichlet(clamped, shell, variable)
    materials = pc.element_field.material_field(
        model, [("E", E), ("nu", NU), ("h", THICKNESS), ("rho", RHO)]
    )
    stiffness = pc.matrix.stiffness(model, materials)
    mass = pc.matrix.mass(shell, materials)
    modes = pc.solver.eigen(stiffness, mass, 4)

    if out:
        for i in (1, 3):
            plate.plot(
                title=f"dyna9 — u_z of mode {i + 1}",
                field=modes[i]["shape"],
                component="u_z",
                cmap="viridis",
                save=os.path.join(out, f"mode_{i + 1}.svg"),
            )
    return {
        f"f{i + 1}": math.sqrt(m["eigenvalue"]) / (2.0 * math.pi)
        for i, m in enumerate(modes)
    }


if __name__ == "__main__":
    print(main("."))
