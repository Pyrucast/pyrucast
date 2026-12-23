"""ortho-coq4 — clamped orthotropic square plate under pressure, in shell elements.

Problem: a square plate of side 2000 mm and thickness 50 mm, clamped on its four
sides, carries a uniform pressure of 0.5 MPa. Its material is orthotropic, ten
times stiffer along one axis of the plate than along the other. Four
descriptions — first axis along x or y, E_1 the larger or the smaller — must
give the same deflection at the centre.

Mesh: the `.dgibi` file's — 4 × 4 QUA4.

Running::

    python validation/01_elasticity/ortho-coq4/run.py
"""

import os

import pyrucast as pc

HALF, THICKNESS = 1000.0, 50.0  # mm
PRESSURE = 0.5  # MPa, towards −z
N = 4
E_STIFF, E_SOFT = 2e5, 2e4  # MPa
G = (E_STIFF + E_SOFT) / 2.0 / 2.6
X_AXIS, Y_AXIS = (1.0, 0.0, 0.0), (0.0, 1.0, 0.0)

# Fibre, E_1, E_2, nu_12 of each description.
CASES = [
    (X_AXIS, E_STIFF, E_SOFT, 0.3),
    (X_AXIS, E_SOFT, E_STIFF, 0.03),
    (Y_AXIS, E_STIFF, E_SOFT, 0.3),
    (Y_AXIS, E_SOFT, E_STIFF, 0.03),
]


def main(out: str | None = None) -> dict[str, float]:
    coords = pc.Coords(3)
    p1 = coords.add_node([-HALF, -HALF, 0.0])
    p2 = coords.add_node([HALF, -HALF, 0.0])
    plate = pc.mesh.extrude(pc.mesh.line(p1, p2, N), [0.0, 2.0 * HALF, 0.0], N)
    sides = pc.mesh.consolidate(pc.mesh.to_poi1(pc.mesh.border(plate)))
    centre = plate.nearest_node([0.0, 0.0, 0.0])

    fes = pc.FiniteElementSpace(plate)
    shell = pc.model.shell(fes, "thick", symmetry="orthotropic")
    model = shell | pc.model.flux(fes, shell, "f_z")
    for variable in shell.primal_vars():
        model = model | pc.model.dirichlet(sides, shell, variable)

    values = {}
    for i, (fibre, e_1, e_2, nu_12) in enumerate(CASES):
        materials = pc.element_field.material_field(
            model,
            [
                ("E_1", e_1),
                ("E_2", e_2),
                ("nu_12", nu_12),
                ("G_12", G),
                ("G_13", G),
                ("G_23", G),
                ("h", THICKNESS),
                ("V1X", fibre[0]),
                ("V1Y", fibre[1]),
                ("V1Z", fibre[2]),
                ("phi_f_z", -PRESSURE),
            ],
        )
        forces = pc.node_field.external_forces(model, materials)
        u = pc.solver.solve(pc.matrix.stiffness(model, materials), forces)
        values[f"uz_{i + 1}"] = u.value(centre, "u_z")
    for i in (1, 2, 3):
        values[f"difference_{i}{i + 1}"] = abs(
            values[f"uz_{i + 1}"] - values[f"uz_{i}"]
        )

    if out:
        plate.plot(
            title="ortho-coq4 — u_z (mm)",
            field=u,
            component="u_z",
            cmap="viridis",
            save=os.path.join(out, "u_z.svg"),
        )
    return values


if __name__ == "__main__":
    print(main("."))
