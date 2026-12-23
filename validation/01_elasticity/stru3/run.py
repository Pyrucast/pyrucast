"""stru3 — orthotropic plate stiffened by ribs, simply supported, uniform pressure.

Problem: a plate of 2 × 1 m, 6 mm thick, carries six ribs 0.1 m deep and is
simply supported along its four sides; a uniform pressure of 5e4 Pa pushes it
down. The material is orthotropic, its first axis along y (vertical in no rib:
along the ribs). A quarter is meshed: the central rib counts for half its
thickness (5 mm). Reference (SSLS34/91, comparison with other codes): the
deflection at the centre of the plate and the largest one.

Mesh: 36 × 20 × 2 TRI3 on the plate and 20 × 4 × 2 on each rib, as in the
`.dgibi` file; the diagonals of the triangles may differ.

Running::

    python validation/01_elasticity/stru3/run.py
"""

import pyrucast as pc

E_1, E_2, NU_12, G_12 = 2e11, 0.74e11, 0.3, 0.222e11  # Pa
LENGTH, WIDTH, DEPTH = 1.0, 0.5, 0.1  # the quarter of the plate, the ribs
H_PLATE, H_RIB, H_CENTRAL_RIB = 0.006, 0.01, 0.005
RIB_POSITIONS = (0.0, 0.33333, 0.66667)
PRESSURE = 5e4  # Pa, towards −z
TOL = 1e-3


def main(out: str | None = None) -> dict[str, float]:
    coords = pc.Coords(3)

    def rectangle(origin, along, n_along, across, n_across):
        a = coords.add_node(list(origin))
        b = coords.add_node([o + d for o, d in zip(origin, along, strict=True)])
        return pc.mesh.extrude(
            pc.mesh.line(a, b, n_along), list(across), n_across, "TRI3"
        )

    top = rectangle((0.0, 0.0, 0.0), (LENGTH, 0.0, 0.0), 36, (0.0, WIDTH, 0.0), 20)
    ribs = [
        rectangle((x, 0.0, 0.0), (0.0, WIDTH, 0.0), 20, (0.0, 0.0, -DEPTH), 4)
        for x in RIB_POSITIONS
    ]
    # Zone 0 is the plate, zones 1 to 3 the ribs.
    structure = pc.mesh.merge_nodes(top | ribs[0] | ribs[1] | ribs[2], TOL)
    centre = structure.nearest_node([0.0, 0.0, 0.0])

    def on_plane(point, normal):
        return pc.mesh.points_on_plane(structure, list(point), list(normal), 1e-4)

    origin = (0.0, 0.0, 0.0)
    symmetry_x = on_plane(origin, (1.0, 0.0, 0.0))
    symmetry_y = on_plane(origin, (0.0, 1.0, 0.0))
    # The supported sides carry the plate only, not the ends of the ribs.
    side_y = pc.mesh.points_on_line(structure, [0.0, WIDTH, 0.0], [LENGTH, WIDTH, 0.0])
    side_x = pc.mesh.points_on_line(structure, [LENGTH, 0.0, 0.0], [LENGTH, WIDTH, 0.0])
    blocked = {
        "u_x": symmetry_x,
        "u_y": symmetry_y,
        "u_z": side_y | side_x,
        "r_x": symmetry_y | side_x,
        "r_y": symmetry_x | side_y,
        "r_z": symmetry_x | symmetry_y,
    }

    fes = pc.FiniteElementSpace(structure)
    shell = pc.model.shell(fes, "kirchhoff", symmetry="orthotropic")
    constraints = [
        pc.model.dirichlet(pc.mesh.consolidate(nodes), shell, variable)
        for variable, nodes in blocked.items()
    ]
    pressure = pc.model.flux(fes[0:1], shell, "f_z")
    model = shell | pressure
    for constraint in constraints:
        model = model | constraint

    laminate = [
        ("E_1", E_1),
        ("E_2", E_2),
        ("nu_12", NU_12),
        ("G_12", G_12),
        ("V1X", 0.0),
        ("V1Y", 1.0),
        ("V1Z", 0.0),
    ]
    thicknesses = [H_PLATE, H_CENTRAL_RIB, H_RIB, H_RIB]
    materials = pc.element_field.material_field(pressure, [("phi_f_z", -PRESSURE)])
    for i, h in enumerate(thicknesses):
        materials = materials | pc.element_field.material_field(
            shell[i : i + 1], [*laminate, ("h", h)]
        )
    forces = pc.node_field.external_forces(model, materials)
    u = pc.solver.solve(pc.matrix.stiffness(model, materials), forces)

    return {"uz_C": u.value(centre, "u_z"), "uz_min": u.min("u_z")}


if __name__ == "__main__":
    print(main("."))
