"""vibr3 — tapered cantilever beam, in-plane vibrations (NAFEMS FV32).

Problem: a beam 10 m long, 5 m deep at the clamp and 1 m deep at the tip,
vibrates in its plane. Reference: the first six eigenfrequencies.

Mesh: the `.dgibi` file's — 4 QUA8 across the depth and 8 along the beam. The
`.dgibi` file sets no 2-D mode, and Cast3M's default is plane strain.

Running::

    python validation/12_dynamics/vibr3/run.py
"""

import math
import os

import pyrucast as pc

E, NU, RHO = 2e11, 0.3, 8e3
LENGTH, DEPTH_CLAMP, DEPTH_TIP = 10.0, 5.0, 1.0


def main(out: str | None = None) -> dict[str, float]:
    coords = pc.Coords(2)
    p1 = coords.add_node([0.0, -DEPTH_CLAMP / 2.0])
    p2 = coords.add_node([0.0, DEPTH_CLAMP / 2.0])
    p3 = coords.add_node([LENGTH, DEPTH_TIP / 2.0])
    p4 = coords.add_node([LENGTH, -DEPTH_TIP / 2.0])
    beam = pc.mesh.transfinite(
        pc.mesh.line(p1, p4, 8, "SEG3"),
        pc.mesh.line(p4, p3, 4, "SEG3"),
        pc.mesh.line(p3, p2, 8, "SEG3"),
        pc.mesh.line(p2, p1, 4, "SEG3"),
    )
    clamped = pc.mesh.points_on_plane(beam, [0.0, 0.0], [1.0, 0.0])

    elasticity = pc.model.elasticity(pc.FiniteElementSpace(beam), "plane_strain")
    model = (
        elasticity
        | pc.model.dirichlet(clamped, elasticity, "u_x")
        | pc.model.dirichlet(clamped, elasticity, "u_y")
    )
    materials = pc.element_field.material_field(
        model, [("E", E), ("nu", NU), ("rho", RHO)]
    )
    stiffness = pc.matrix.stiffness(model, materials)
    mass = pc.matrix.mass(elasticity, materials)
    modes = pc.solver.eigen(stiffness, mass, 6)

    if out:
        beam.plot(title="vibr3 — QUA8 mesh", save=os.path.join(out, "mesh.svg"))
    return {
        f"f{i + 1}": math.sqrt(m["eigenvalue"]) / (2.0 * math.pi)
        for i, m in enumerate(modes)
    }


if __name__ == "__main__":
    print(main("."))
