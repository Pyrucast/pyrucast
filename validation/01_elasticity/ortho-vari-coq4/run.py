"""ortho-vari-coq4 — energy of an orthotropic shell element, twelve orientations.

Problem: a unit square of one QUA4 shell, 0.01 thick, is given two membrane
displacement fields: (1) u_x = 0.001·x, a stretching; (2) u_x = 0.001·y, a
shearing. The first axis of its orthotropic material turns by steps of 7° from x,
up to 84°. Reference: the strain energy, from the Hooke matrix turned by the
angle θ:

    Q11(θ) = Q11 cos⁴θ + 2 (Q12 + 2 Q66) cos²θ sin²θ + Q22 sin⁴θ
    Q66(θ) = Q66 (cos⁴θ + sin⁴θ) + (Q11 + Q22 − 2 Q12 − 2 Q66) cos²θ sin²θ

It is read three ways: from the stiffness matrix, from the nodal forces of the
shell forces and from the integral of force times strain.

The shell ties its rotation about the normal, r_z, to the rotation of the
membrane in its plane, ω_z = (∂u_y/∂x − ∂u_x/∂y) / 2. Field 2 turns the membrane
by ω_z = −0.0005: its nodes are given r_z = ω_z, which leaves the tie at rest.

Running::

    python validation/01_elasticity/ortho-vari-coq4/run.py
"""

import math

import pyrucast as pc

EPSILON, THICKNESS = 1e-3, 0.01
E1, E2, NU12 = 1e11, 1e10, 0.3
G12, G13, G23 = 1e9, 3e9, 5e9
ANGLES = [7.0 * i for i in range(1, 13)]  # degrees
SHOWN = (7.0, 42.0, 84.0)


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
    coords = pc.Coords(3)
    a = coords.add_node([0.0, 0.0, 0.0])
    b = coords.add_node([1.0, 0.0, 0.0])
    square = pc.mesh.extrude(pc.mesh.line(a, b, 1), [0.0, 1.0, 0.0], 1)
    model = pc.model.shell(
        pc.FiniteElementSpace(square), "thick", symmetry="orthotropic"
    )
    x = pc.node_field.positions(square, ["X"])
    y = pc.node_field.positions(square, ["Y"])
    zero = 0.0 * x
    held = zero.rename_component("X", "u_y")
    for name in ("u_z", "r_x", "r_y"):
        held = held | zero.rename_component("X", name)
    r_z = zero.rename_component("X", "r_z")
    fields = [
        EPSILON * x.rename_component("X", "u_x") | held | r_z,
        EPSILON * y.rename_component("Y", "u_x") | held | (r_z - 0.5 * EPSILON),
    ]
    work = list(zip(model.primal_vars(), model.dual_vars()))

    values, worst = {}, 0.0
    for i, u in enumerate(fields, start=1):
        for theta in ANGLES:
            angle = math.radians(theta)
            materials = pc.element_field.material_field(
                model,
                [
                    ("E_1", E1),
                    ("E_2", E2),
                    ("nu_12", NU12),
                    ("G_12", G12),
                    ("G_13", G13),
                    ("G_23", G23),
                    ("h", THICKNESS),
                    ("V1X", math.cos(angle)),
                    ("V1Y", math.sin(angle)),
                    ("V1Z", 0.0),
                ],
            )
            strain = pc.element_field.strain(model, u, materials)
            forces = pc.element_field.integrate_behavior(
                model,
                pc.element_field.initial_state(model, materials),
                strain,
                materials,
            )
            # Each force under the name of the strain it works with.
            paired = forces
            for force, name in zip(forces.components(), strain.components()):
                paired = paired.rename_component(force, name)
            energies = [
                pc.measure.xty(u, pc.matrix.stiffness(model, materials) * u, work),
                pc.measure.xty(
                    u, pc.node_field.internal_forces(model, forces, u, materials), work
                ),
                pc.measure.integral(pc.field.psca(paired, strain), "psca"),
            ]
            energies = [0.5 * e for e in energies]
            if theta in SHOWN:
                values[f"energy_{i}_{theta:.0f}"] = energies[0]
            worst = max(worst, *(abs(e / exact(i, theta) - 1.0) for e in energies))
    return values | {"worst": worst}


if __name__ == "__main__":
    print(main("."))
