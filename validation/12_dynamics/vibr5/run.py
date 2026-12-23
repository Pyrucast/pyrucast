"""vibr5 — free thick cylinder, axisymmetric vibrations (NAFEMS FV41).

Problem: a cylinder of inner radius 1.8 m, outer radius 2.2 m and height 10 m,
free, vibrates without losing its symmetry of revolution. Reference: its first
six eigenfrequencies; the first, zero, is the translation along the axis.

Mesh: the `.dgibi` file's — 1 QUA8 through the thickness and 8 along the axis.

Running::

    python validation/12_dynamics/vibr5/run.py
"""

import math

import pyrucast as pc

E, NU, RHO = 2e11, 0.3, 8e3
R_IN, R_OUT, HEIGHT = 1.8, 2.2, 10.0
# A free structure has a zero eigenvalue: the search starts below it.
SHIFT = -((2.0 * math.pi * 50.0) ** 2)


def main(out: str | None = None) -> dict[str, float]:
    coords = pc.Coords.axisymmetric()
    p1 = coords.add_node([R_IN, 0.0])
    p2 = coords.add_node([R_OUT, 0.0])
    cylinder = pc.mesh.extrude(
        pc.mesh.line(p1, p2, 1, "SEG3"), [0.0, HEIGHT], 8, "QUA8"
    )
    elasticity = pc.model.elasticity(pc.FiniteElementSpace(cylinder), "axisymmetric")
    materials = pc.element_field.material_field(
        elasticity, [("E", E), ("nu", NU), ("rho", RHO)]
    )
    stiffness = pc.matrix.stiffness(elasticity, materials)
    mass = pc.matrix.mass(elasticity, materials)
    modes = pc.solver.eigen(stiffness, mass, 6, shift=SHIFT)
    # The zero eigenvalue comes out as a round-off of either sign.
    return {
        f"f{i + 1}": math.sqrt(abs(m["eigenvalue"])) / (2.0 * math.pi)
        for i, m in enumerate(modes)
    }


if __name__ == "__main__":
    print(main("."))
