"""Python tests for the imposed mean value (`model.mean_value`).

One relation `(1/N) Σᵢ u(nodeᵢ) = g` over a set of nodes, through one Lagrange
multiplier: the mean is imposed, the shape is left free.
"""

import pyrucast

NX, NY = 4, 3
DELTA = 0.01


def test_mean_value_holds_the_mean_not_the_shape():
    """A plate clamped on its left edge, the mean `u_x` of its right edge
    imposed to δ: the mean, recomputed from the nodal values, is δ, while the
    edge itself does not stay straight."""
    c = pyrucast.Coords(2)
    grid = [
        [c.add_node([float(i), float(j)]) for i in range(NX + 1)] for j in range(NY + 1)
    ]
    plate = pyrucast.Mesh(c, "QUA4")
    for j in range(NY):
        for i in range(NX):
            plate.unit().add_cell(
                [grid[j][i], grid[j][i + 1], grid[j + 1][i + 1], grid[j + 1][i]]
            )
    left = pyrucast.mesh.poi1_from_nodes([row[0] for row in grid])
    right_nodes = [row[NX] for row in grid]
    right = pyrucast.mesh.poi1_from_nodes(right_nodes)

    solid = pyrucast.model.elasticity(
        pyrucast.FiniteElementSpace(plate), "plane_stress"
    )
    clamp = pyrucast.model.dirichlet(left, solid, "u_x") | pyrucast.model.dirichlet(
        left, solid, "u_y"
    )
    mean = pyrucast.model.mean_value(right, solid, "u_x")
    model = solid | clamp | mean
    materials = pyrucast.element_field.material_field(model, [("E", 1.0), ("nu", 0.3)])
    k = pyrucast.matrix.stiffness(model, materials)
    solution = pyrucast.solver.solve(k, mean.constraint_rhs_by_index([(0, DELTA)]))

    values = [solution.value(node, "u_x") for node in right_nodes]
    assert abs(sum(values) / len(values) - DELTA) < 1e-12
    # Not a Dirichlet: along the edge, `u_x` spreads by more than a tenth of δ.
    assert max(values) - min(values) > 0.1 * DELTA
