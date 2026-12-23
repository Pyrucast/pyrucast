"""Contact2D — an elastic square pressed on a rigid surface it does not touch at first.

Problem: a square of side 10 in plane stress (E = 1000, ν = 0.3) stands 1e-4
above a rigid surface. Its top is moved down by 3e-4: the square crosses the
gap, touches the surface and is squeezed by the remaining 2e-4. Its left side
is held along x and nothing rubs, so the stress is uniform.

Reference: the exact solution. The strain is ε_yy = −2e-4/10 and
ε_xx = −ν·ε_yy, the stress σ_yy = E·ε_yy = −0.02, the bottom right corner moves
by u_x = 10·ε_xx = 6e-5, and the contact carries 0.02 × 10 = 0.2.

Mesh: the `.dgibi` file's — 7 × 7 QUA4 for the square, 5 SEG2 for the surface.

Running::

    python validation/01_elasticity/Contact2D/run.py
"""

import pyrucast as pc

SIDE, N = 10.0, 7
GAP = 1e-4
N_RIGID = 5
E, NU = 1e3, 0.3
UY_TOP = -3e-4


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

    # The contact's own load, its initial gap, and the displacement of the top.
    loads = pc.node_field.external_forces(model, materials) | (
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
