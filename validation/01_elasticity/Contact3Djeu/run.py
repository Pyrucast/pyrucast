"""Contact3Djeu — an elastic cube pressed on a rigid floor that keeps it at a distance.

Problem: a cube of side 10 (E = 1000, ν = 0.3) stands 0.101 above a rigid floor,
and the contact keeps the two bodies at least 1e-3 apart, as a coating of that
thickness would. The top is moved down by 0.101: the bottom stops after 0.1,
1e-3 above the floor, and the cube is squeezed by the remaining 1e-3. Two of its
sides are held, one along x and one along y, and nothing rubs, so the stress is
uniform.

Reference: the exact solution. The strain is ε_zz = −1e-3/10 and
ε_xx = ε_yy = −ν·ε_zz, the stress σ_zz = E·ε_zz = −0.1, the free corner of the
bottom moves by u_x = u_y = 10·ε_xx = 3e-4, and the contact carries
0.1 × 10² = 10.

Mesh: the `.dgibi` file's — 7 × 7 × 7 HEX8 for the cube, 5 × 5 QUA4 for the
floor.

Running::

    python validation/01_elasticity/Contact3Djeu/run.py
"""

import pyrucast as pc

SIDE, N = 10.0, 7
GAP = 0.101
MIN_DISTANCE = 1e-3
FLOOR_SIDE, N_FLOOR = 20.0, 5
E, NU = 1e3, 0.3
UZ_TOP = -0.101


def main(out: str | None = None) -> dict[str, float]:
    coords = pc.Coords(3)
    edge = pc.mesh.line(
        coords.add_node([-SIDE / 2.0, 0.0, GAP]),
        coords.add_node([SIDE / 2.0, 0.0, GAP]),
        N,
    )
    bottom = pc.mesh.extrude(edge, [0.0, SIDE, 0.0], N)
    cube = pc.mesh.extrude(bottom, [0.0, 0.0, SIDE], N)
    side_x = pc.mesh.points_on_plane(cube, [-SIDE / 2.0, 0.0, 0.0], [1.0, 0.0, 0.0])
    side_y = pc.mesh.points_on_plane(cube, [0.0, 0.0, 0.0], [0.0, 1.0, 0.0])
    top = pc.mesh.points_on_plane(cube, [0.0, 0.0, GAP + SIDE], [0.0, 0.0, 1.0])
    free_corner = bottom.nearest_node([SIDE / 2.0, SIDE, GAP])
    # Drawn along x, then swept along y: its normal points up, toward the cube.
    floor_edge = pc.mesh.line(
        coords.add_node([-FLOOR_SIDE / 2.0, -5.0, 0.0]),
        coords.add_node([FLOOR_SIDE / 2.0, -5.0, 0.0]),
        N_FLOOR,
    )
    floor = pc.mesh.extrude(floor_edge, [0.0, FLOOR_SIDE, 0.0], N_FLOOR)

    elasticity = pc.model.elasticity(pc.FiniteElementSpace(cube), "full_3d")
    pressed = pc.model.dirichlet(top, elasticity, "u_z")
    contact = pc.model.contact(bottom, floor, elasticity)
    model = (
        elasticity
        | pc.model.dirichlet(side_x, elasticity, "u_x")
        | pc.model.dirichlet(side_y, elasticity, "u_y")
        | pc.model.dirichlet(floor, elasticity, "u_x")
        | pc.model.dirichlet(floor, elasticity, "u_y")
        | pc.model.dirichlet(floor, elasticity, "u_z")
        | pressed
        | contact
    )
    materials = pc.element_field.material_field(model, [("E", E), ("nu", NU)])

    # The contact asks for n·Δu ≥ −gap, and carries −gap as its own load. The
    # distance to keep is added to it: n·Δu ≥ −gap + distance.
    distance = pc.NodeField(contact.multiplier_mesh(), ["imposed"]) + MIN_DISTANCE
    loads = (pc.node_field.external_forces(model, materials) + distance) | (
        pc.NodeField(pressed.multiplier_mesh(), ["imposed"]) + UZ_TOP
    )
    u = pc.solver.solve(pc.matrix.stiffness(model, materials), loads)

    strain = pc.element_field.strain(elasticity, u, materials)
    stress = pc.element_field.elastic_stress(elasticity, strain, materials)
    # One multiplier per node of the bottom: minus the force that pushes it up.
    multipliers = u.restrict(contact.multiplier_mesh())

    return {
        "uz_bottom": u.restrict(bottom).min("u_z"),
        "ux_corner": u.value(free_corner, "u_x"),
        "uy_corner": u.value(free_corner, "u_y"),
        "szz_min": stress.min("sigma_zz"),
        "szz_max": stress.max("sigma_zz"),
        "force": -multipliers.sum("lambda"),
    }


if __name__ == "__main__":
    print(main("."))
