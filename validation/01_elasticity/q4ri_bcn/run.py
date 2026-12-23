"""q4ri_bcn — a square stretched in two directions, one Gauss point per QUA4.

Problem: a square of side 10, in plane strain, is stretched by 0.01 along x and
along y by the displacements imposed on its sides. With nu = 0 each direction
works alone: the strain is 1e-3 in both. Reference: sigma_xx = sigma_yy =
E · 1e-3 = 1e4, sigma_zz = sigma_xy = 0, and u = 1e-3 · (x, y).

One Gauss point per QUA4 sees no strain in the displacements that alternate in
sign from one node to the next (hourglass modes). The conditions on the four
sides leave none of them free: the matrix can be inverted, which the solver is
asked to check, and the displacement is compared at every node.

Mesh: the `.dgibi` file's — 10 × 10 QUA4.

Running::

    python validation/01_elasticity/q4ri_bcn/run.py
"""

import pyrucast as pc

E, NU = 1e7, 0.0
SIDE = 10.0
N = 10
STRETCH = 0.01  # displacement imposed on the sides x = SIDE and y = SIDE
INNER = [3.0, 7.0]  # an inner node


def main(out: str | None = None) -> dict[str, float]:
    coords = pc.Coords(2)
    a = coords.add_node([0.0, 0.0])
    b = coords.add_node([SIDE, 0.0])
    bottom = pc.mesh.line(a, b, N)
    square = pc.mesh.extrude(bottom, [0.0, SIDE], N)
    top = pc.mesh.points_on_plane(square, [0.0, SIDE], [0.0, 1.0])
    left = pc.mesh.points_on_plane(square, [0.0, 0.0], [1.0, 0.0])
    right = pc.mesh.points_on_plane(square, [SIDE, 0.0], [1.0, 0.0])

    # "REDUCED": one Gauss point, at the centre of each cell.
    fes = pc.FiniteElementSpace(square, quadrature="REDUCED")
    elasticity = pc.model.elasticity(fes, "plane_strain")
    pulled_x = pc.model.dirichlet(right, elasticity, "u_x")
    pulled_y = pc.model.dirichlet(top, elasticity, "u_y")
    model = (
        elasticity
        | pc.model.dirichlet(bottom, elasticity, "u_y")
        | pc.model.dirichlet(left, elasticity, "u_x")
        | pulled_x
        | pulled_y
    )
    materials = pc.element_field.material_field(model, [("E", E), ("nu", NU)])
    imposed = (pc.NodeField(pulled_x.multiplier_mesh(), ["imposed"]) + STRETCH) | (
        pc.NodeField(pulled_y.multiplier_mesh(), ["imposed"]) + STRETCH
    )
    stiffness = pc.matrix.stiffness(model, materials)
    u = pc.solver.solve(stiffness, imposed, check_singular=True)

    # The stress, from the elastic matrix and from the law itself; norm(0) is the
    # largest absolute value.
    strain = pc.element_field.strain(model, u, materials)
    stress = pc.element_field.elastic_stress(model, strain, materials)
    start = pc.element_field.initial_state(model, materials)
    state = pc.element_field.integrate_behavior(model, start, strain, materials)
    stress_gap = stress - state.filter_components(stress.components())

    exact = STRETCH / SIDE * pc.node_field.positions(square, ["X", "Y"])
    exact = exact.rename_component("X", "u_x").rename_component("Y", "u_y")
    u_gap = u.restrict(square) - exact
    inner = square.nearest_node(INNER)

    return {
        "stress_gap": stress_gap.norm(0),
        "sxx_min": stress.min("sigma_xx"),
        "sxx_max": stress.max("sigma_xx"),
        "syy_min": stress.min("sigma_yy"),
        "syy_max": stress.max("sigma_yy"),
        "szz": stress.norm(0, ["sigma_zz"]),
        "sxy": stress.norm(0, ["sigma_xy"]),
        "ux_inner": u.value(inner, "u_x"),
        "uy_inner": u.value(inner, "u_y"),
        "u_gap": u_gap.norm(0),
    }


if __name__ == "__main__":
    print(main("."))
