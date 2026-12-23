"""ortho-vari-2D — energy of an orthotropic plane-stress element, twelve orientations.

Problem: a unit square of one QUA4, 0.01 thick, is given two displacement fields:
(1) u_x = 0.001·x, a stretching; (2) u_x = 0.001·y, a shearing. The first axis of
its orthotropic material turns by steps of 7° from x, up to 84°. Reference: the
strain energy, from the Hooke matrix turned by the angle θ:

    Q11(θ) = Q11 cos⁴θ + 2 (Q12 + 2 Q66) cos²θ sin²θ + Q22 sin⁴θ
    Q66(θ) = Q66 (cos⁴θ + sin⁴θ) + (Q11 + Q22 − 2 Q12 − 2 Q66) cos²θ sin²θ

It is read three ways: from the stiffness matrix, from the nodal forces of the
stress and from the integral of stress times strain.

Running::

    python validation/01_elasticity/ortho-vari-2D/run.py
"""

import math

import pyrucast as pc

EPSILON, THICKNESS = 1e-3, 0.01
E1, E2, E3 = 1e11, 1e10, 5e10
NU12, NU13, NU23 = 0.3, 0.25, 0.2
G12, G13, G23 = 1e9, 3e9, 5e9
ANGLES = [7.0 * i for i in range(1, 13)]  # degrees
SHOWN = (7.0, 42.0, 84.0)
WORK = [("u_x", "f_x"), ("u_y", "f_y")]


def exact(field: int, theta: float) -> float:
    """The energy of the displacement field for the axis at ``theta`` degrees."""
    d = 1.0 - NU12 * NU12 * E2 / E1
    q11, q12, q22, q66 = E1 / d, NU12 * E2 / d, E2 / d, G12
    c2, s2 = math.cos(math.radians(theta)) ** 2, math.sin(math.radians(theta)) ** 2
    if field == 1:
        q = q11 * c2 * c2 + 2.0 * c2 * s2 * (q12 + 2.0 * q66) + q22 * s2 * s2
    else:
        q = q66 * (c2 * c2 + s2 * s2) + s2 * c2 * (q11 + q22 - 2.0 * q12 - 2.0 * q66)
    return 0.5 * q * EPSILON**2 * THICKNESS


def main(out: str | None = None) -> dict[str, float]:
    coords = pc.Coords(2)
    a = coords.add_node([0.0, 0.0])
    b = coords.add_node([1.0, 0.0])
    square = pc.mesh.extrude(pc.mesh.line(a, b, 1), [0.0, 1.0], 1)
    fes = pc.FiniteElementSpace(square)
    model = pc.model.elasticity(fes, "plane_stress", symmetry="orthotropic")
    x = pc.node_field.positions(square, ["X"])
    y = pc.node_field.positions(square, ["Y"])
    held = 0.0 * x.rename_component("X", "u_y")
    fields = [
        EPSILON * x.rename_component("X", "u_x") | held,
        EPSILON * y.rename_component("Y", "u_x") | held,
    ]

    values, worst = {}, 0.0
    for i, u in enumerate(fields, start=1):
        for theta in ANGLES:
            angle = math.radians(theta)
            materials = pc.element_field.material_field(
                model,
                [
                    ("E_1", E1),
                    ("E_2", E2),
                    ("E_3", E3),
                    ("nu_12", NU12),
                    ("nu_13", NU13),
                    ("nu_23", NU23),
                    ("G_12", G12),
                    ("G_13", G13),
                    ("G_23", G23),
                    ("V1X", math.cos(angle)),
                    ("V1Y", math.sin(angle)),
                ],
            )
            strain = pc.element_field.strain(model, u, materials)
            stress = pc.element_field.elastic_stress(model, strain, materials)
            work = pc.element_field.tensor_ddot(stress, strain, "sigma", "eps")
            energies = [
                pc.measure.xty(u, pc.matrix.stiffness(model, materials) * u, WORK),
                pc.measure.xty(
                    u, pc.node_field.internal_forces(model, stress, u, materials), WORK
                ),
                pc.measure.integral(work, "tensor_ddot"),
            ]
            energies = [0.5 * THICKNESS * e for e in energies]
            if theta in SHOWN:
                values[f"energy_{i}_{theta:.0f}"] = energies[0]
            worst = max(worst, *(abs(e / exact(i, theta) - 1.0) for e in energies))
    return values | {"worst": worst}


if __name__ == "__main__":
    print(main("."))
