"""dyna8 — eigenfrequencies of a cantilever beam meshed in solid elements.

Problem: a steel beam 10 m long, of section 1 × 2 m, clamped at one end.
Reference (Timoshenko): its first six eigenfrequencies — bending in the two
planes, torsion and extension.

Mesh: the `.dgibi` file's — 10 HEX20 along the beam, one in the section.

Running::

    python validation/12_dynamics/dyna8/run.py
"""

import math
import os

import pyrucast as pc

E, NU, RHO = 2.1e11, 0.3, 7800.0
LENGTH, WIDTH, HEIGHT = 10.0, 1.0, 2.0
N = 10


def main(out: str | None = None) -> dict[str, float]:
    coords = pc.Coords(3)
    p0 = coords.add_node([0.0, 0.0, 0.0])
    py = coords.add_node([0.0, WIDTH, 0.0])
    section = pc.mesh.extrude(
        pc.mesh.line(p0, py, 1, "SEG3"), [0.0, 0.0, HEIGHT], 1, "QUA8"
    )
    beam = pc.mesh.extrude(section, [LENGTH, 0.0, 0.0], N, "HEX20")
    clamped = pc.mesh.points_on_plane(beam, [0.0, 0.0, 0.0], [1.0, 0.0, 0.0])

    elasticity = pc.model.elasticity(pc.FiniteElementSpace(beam), "full_3d")
    model = elasticity
    for variable in elasticity.primal_vars():
        model = model | pc.model.dirichlet(clamped, elasticity, variable)
    materials = pc.element_field.material_field(
        model, [("E", E), ("nu", NU), ("rho", RHO)]
    )
    stiffness = pc.matrix.stiffness(model, materials)
    mass = pc.matrix.mass(elasticity, materials)
    modes = pc.solver.eigen(stiffness, mass, 6)

    if out:
        beam.plot(title="dyna8 — HEX20 mesh", save=os.path.join(out, "mesh.svg"))
    return {
        f"f{i + 1}": math.sqrt(m["eigenvalue"]) / (2.0 * math.pi)
        for i, m in enumerate(modes)
    }


if __name__ == "__main__":
    print(main("."))
