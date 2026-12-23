"""Contact2Djeu — a square pressed on a rigid surface that keeps it at a distance.

Problem: a square of side 10 in plane stress (E = 1000, ν = 0.3) stands 2e-4
above a rigid surface, and the contact keeps the two bodies at least 1e-4
apart, as a coating of that thickness would. The top is moved down by 2e-4: the
bottom stops after 1e-4, halfway to the surface, and the square is squeezed by
the remaining 1e-4. Its left side is held along x and nothing rubs, so the
stress is uniform.

Reference: the exact solution. The strain is ε_yy = −1e-4/10 and
ε_xx = −ν·ε_yy, the stress σ_yy = E·ε_yy = −0.01, the bottom right corner moves
by u_x = 10·ε_xx = 3e-5, and the contact carries 0.01 × 10 = 0.1.

Mesh: the `.dgibi` file's — 7 × 7 QUA4 for the square, 5 SEG2 for the surface.

Running::

    python validation/01_elasticity/Contact2Djeu/run.py
"""

import pyrucast as pc

SIDE, N = 10.0, 7
GAP = 2e-4
MIN_DISTANCE = 1e-4
N_RIGID = 5
E, NU = 1e3, 0.3
UY_TOP = -2e-4


def main(out: str | None = None) -> dict[str, float]:
    coords = pc.Coords(2)
    left_corner = coords.add_node([-SIDE / 2.0, 1.0])
    right_corner = coords.add_node([SIDE / 2.0, 1.0])
    bottom = pc.mesh.line(left_corner, right_corner, N)
    square = pc.mesh.extrude(bottom, [0.0, SIDE], N)
    left = pc.mesh.points_on_plane(square, [-SIDE / 2.0, 0.0], [1.0, 0.0])
    top = pc.mesh.points_on_plane(square, [0.0, 1.0 + SIDE], [0.0, 1.0])
    # Drawn from right to left: its normal points up, toward the square.
    rigid = pc.mesh.line(
        coords.add_node([SIDE, 1.0 - GAP]),
        coords.add_node([-SIDE, 1.0 - GAP]),
        N_RIGID,
    )

    elasticity = pc.model.elasticity(pc.FiniteElementSpace(square), "plane_stress")
    pressed = pc.model.dirichlet(top, elasticity, "u_y")
    contact = pc.model.contact(bottom, rigid, elasticity)
    model = (
        elasticity
        | pc.model.dirichlet(left, elasticity, "u_x")
        | pc.model.dirichlet(rigid, elasticity, "u_x")
        | pc.model.dirichlet(rigid, elasticity, "u_y")
        | pressed
        | contact
    )
    materials = pc.element_field.material_field(model, [("E", E), ("nu", NU)])

    # The contact asks for n·Δu ≥ −gap, and carries −gap as its own load. The
    # distance to keep is added to it: n·Δu ≥ −gap + distance.
    distance = pc.NodeField(contact.multiplier_mesh(), ["imposed"]) + MIN_DISTANCE
    loads = (pc.node_field.external_forces(model, materials) + distance) | (
        pc.NodeField(pressed.multiplier_mesh(), ["imposed"]) + UY_TOP
    )
    u = pc.solver.solve(pc.matrix.stiffness(model, materials), loads)

    strain = pc.element_field.strain(elasticity, u, materials)
    stress = pc.element_field.elastic_stress(elasticity, strain, materials)
    # One multiplier per node of the bottom: minus the force that pushes it up.
    multipliers = u.restrict(contact.multiplier_mesh())

    return {
        "uy_bottom": u.restrict(bottom).min("u_y"),
        "ux_corner": u.value(right_corner, "u_x"),
        "syy_min": stress.min("sigma_yy"),
        "syy_max": stress.max("sigma_yy"),
        "force": -multipliers.sum("lambda"),
    }


if __name__ == "__main__":
    print(main("."))
