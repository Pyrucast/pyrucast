"""relamili — mid-side nodes of a quadratic element tied to its corners.

Problem: one corner of a unit square (plane strain), then of a unit cube, is
moved while the other corners are held. Relations make each mid-side node
follow the two ends of its side: its displacement is their mean. Such relations
keep the sides of a quadratic element straight, as contact between linear
facets needs. Reference (closed form): the displacement is that of the moved
corner times x·y, or x·y·z, whence the force that moves the corner and the
forces of the relations.

Mesh: the `.dgibi` file's — one QUA8, then one HEX20.

Running::

    python validation/01_elasticity/relamili/run.py
"""

import pyrucast as pc

E, NU = 1e9, 0.45
MOVE_2D = [0.1, 0.2]  # of the corner (1, 1)
MOVE_3D = [0.1, 0.1, 0.1]  # of the corner (1, 1, 1)


def solve(
    mesh: pc.Mesh, corner_type: str, n_corners: int, kinematics: str, move: list[float]
) -> tuple[pc.NodeField, pc.NodeField, pc.NodeField]:
    """The displacement, the forces that hold and move the corners of the only
    cell of `mesh`, and the forces of the relations on all its nodes."""
    nodes = [mesh.node(0, 0, i) for i in range(mesh.to_poi1().cell_count)]
    corners, mid_sides = nodes[:n_corners], nodes[n_corners:]
    moved = mesh.nearest_node([1.0] * len(move))

    elasticity = pc.model.elasticity(pc.FiniteElementSpace(mesh), kinematics)
    variables = elasticity.primal_vars()
    # The linear element on the corners: at the middle of a side, its
    # interpolation is the mean of the two ends.
    linear = pc.Mesh(mesh.coords(), corner_type)
    linear.unit().add_cell(corners)
    relations = pc.model.embedded(
        pc.mesh.poi1_from_nodes(mid_sides), linear, elasticity, variables
    )
    supports = pc.Model.empty()
    load = pc.NodeField.empty()
    for variable, value in zip(variables, move):
        support = pc.model.dirichlet(
            pc.mesh.poi1_from_nodes(corners), elasticity, variable
        )
        supports = supports | support
        load = load | support.constraint_rhs([(moved, value)])

    model = elasticity | supports | relations
    materials = pc.element_field.material_field(model, [("E", E), ("nu", NU)])
    u = pc.solver.solve(pc.matrix.stiffness(model, materials), load)
    reactions, ties = (
        -pc.node_field.internal_forces(
            part, pc.element_field.initial_state(part, materials), u, materials
        )
        for part in (supports, relations)
    )
    return u, reactions, ties


def main(out: str | None = None) -> dict[str, float]:
    # 2-D: the square.
    coords = pc.Coords(2)
    side = pc.mesh.line(
        coords.add_node([0.0, 0.0]), coords.add_node([1.0, 0.0]), 1, "SEG3"
    )
    square = pc.mesh.extrude(side, [0.0, 1.0], 1, "QUA8")
    u, reactions, ties = solve(square, "QUA4", 4, "plane_strain", MOVE_2D)
    corner = square.nearest_node([1.0, 1.0])
    right = square.nearest_node([1.0, 0.5])
    top = square.nearest_node([0.5, 1.0])
    gaps = [
        abs(u.value(node, variable) - 0.5 * value)
        for node in (right, top)
        for variable, value in zip(["u_x", "u_y"], MOVE_2D)
    ]
    values = {
        "error_2d": sum(gaps) / max(MOVE_2D),
        "uy_right_2d": u.value(right, "u_y"),
        "fx_corner_2d": reactions.value(corner, "f_x"),
        "fy_corner_2d": reactions.value(corner, "f_y"),
        "fy_right_2d": ties.value(right, "f_y"),
    }

    # 3-D: the cube.
    coords = pc.Coords(3)
    side = pc.mesh.line(
        coords.add_node([0.0, 0.0, 0.0]), coords.add_node([1.0, 0.0, 0.0]), 1, "SEG3"
    )
    base = pc.mesh.extrude(side, [0.0, 1.0, 0.0], 1, "QUA8")
    cube = pc.mesh.extrude(base, [0.0, 0.0, 1.0], 1, "HEX20")
    u, reactions, ties = solve(cube, "HEX8", 8, "full_3d", MOVE_3D)
    corner = cube.nearest_node([1.0, 1.0, 1.0])
    vertical = cube.nearest_node([1.0, 1.0, 0.5])
    middles = [
        vertical,
        cube.nearest_node([1.0, 0.5, 1.0]),
        cube.nearest_node([0.5, 1.0, 1.0]),
    ]
    total = sum(u.value(node, v) for node in middles for v in ["u_x", "u_y", "u_z"])
    values |= {
        "error_3d": abs(total - 4.5 * MOVE_3D[0]) / MOVE_3D[0],
        "ux_vertical_3d": u.value(vertical, "u_x"),
        "fx_corner_3d": reactions.value(corner, "f_x"),
        "fx_vertical_3d": ties.value(vertical, "f_x"),
        "fz_vertical_3d": ties.value(vertical, "f_z"),
    }
    return values


if __name__ == "__main__":
    print(main("."))
