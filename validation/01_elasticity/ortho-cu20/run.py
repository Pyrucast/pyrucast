"""ortho-cu20 — clamped orthotropic square plate under pressure, in solid elements.

Problem: a square plate of side 2000 mm and thickness 50 mm, clamped on its four
sides, carries a uniform pressure of 0.5 MPa. Its material is orthotropic, ten
times stiffer along one axis of the plate than along the other. Two
descriptions of materials turned by 90° must give the same deflection at the
centre: (1) first axis along x, E_1 = 2e5, E_2 = 2e4; (2) first axis along y,
E_1 = 2e4, E_2 = 2e5.

Mesh: the `.dgibi` file's — 4 × 4 × 1 HEX20.

Running::

    python validation/01_elasticity/ortho-cu20/run.py
"""

import os

import pyrucast as pc

HALF, THICKNESS = 1000.0, 50.0  # mm
PRESSURE = 0.5  # MPa, on the face z = 0, towards the plate
N = 4
E_STIFF, E_SOFT, E_3 = 2e5, 2e4, 2e3  # MPa
G = (E_STIFF + E_SOFT + E_3) / 3.0 / 2.6

# Axis 1, axis 2, E_1, E_2, nu_12 of each description.
CASES = [
    ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), E_STIFF, E_SOFT, 0.3),
    ((0.0, 1.0, 0.0), (1.0, 0.0, 0.0), E_SOFT, E_STIFF, 0.03),
]


def main(out: str | None = None) -> dict[str, float]:
    coords = pc.Coords(3)
    p1 = coords.add_node([-HALF, -HALF, -THICKNESS])
    p2 = coords.add_node([HALF, -HALF, -THICKNESS])
    bottom = pc.mesh.extrude(
        pc.mesh.line(p1, p2, N, "SEG3"), [0.0, 2.0 * HALF, 0.0], N, "QUA8"
    )
    plate = pc.mesh.extrude(bottom, [0.0, 0.0, THICKNESS], 1, "HEX20")
    top_nodes = pc.mesh.points_on_plane(plate, [0.0, 0.0, 0.0], [0.0, 0.0, 1.0])
    top = pc.mesh.elements_on(pc.mesh.skin(plate), top_nodes)
    sides = pc.mesh.consolidate(
        pc.mesh.points_on_plane(plate, [-HALF, 0.0, 0.0], [1.0, 0.0, 0.0])
        | pc.mesh.points_on_plane(plate, [HALF, 0.0, 0.0], [1.0, 0.0, 0.0])
        | pc.mesh.points_on_plane(plate, [0.0, -HALF, 0.0], [0.0, 1.0, 0.0])
        | pc.mesh.points_on_plane(plate, [0.0, HALF, 0.0], [0.0, 1.0, 0.0])
    )
    centre = plate.nearest_node([0.0, 0.0, 0.0])

    elasticity = pc.model.elasticity(
        pc.FiniteElementSpace(plate), "full_3d", symmetry="orthotropic"
    )
    model = elasticity | pc.model.flux(pc.FiniteElementSpace(top), elasticity, "f_z")
    for variable in elasticity.primal_vars():
        model = model | pc.model.dirichlet(sides, elasticity, variable)

    values = {}
    for i, (axis_1, axis_2, e_1, e_2, nu_12) in enumerate(CASES):
        materials = pc.element_field.material_field(
            model,
            [
                ("E_1", e_1),
                ("E_2", e_2),
                ("E_3", E_3),
                ("nu_12", nu_12),
                ("nu_13", 0.3),
                ("nu_23", 0.3),
                ("G_12", G),
                ("G_13", G),
                ("G_23", G),
                ("V1X", axis_1[0]),
                ("V1Y", axis_1[1]),
                ("V1Z", axis_1[2]),
                ("V2X", axis_2[0]),
                ("V2Y", axis_2[1]),
                ("V2Z", axis_2[2]),
                ("phi_f_z", -PRESSURE),
            ],
        )
        forces = pc.node_field.external_forces(model, materials)
        u = pc.solver.solve(pc.matrix.stiffness(model, materials), forces)
        values[f"uz_{i + 1}"] = u.value(centre, "u_z")
        if out:
            plate.plot(
                title=f"ortho-cu20 — u_z (mm), description {i + 1}",
                field=u,
                component="u_z",
                cmap="viridis",
                save=os.path.join(out, f"u_z_{i + 1}.svg"),
            )
    values["difference"] = abs(values["uz_2"] - values["uz_1"])
    return values


if __name__ == "__main__":
    print(main("."))
