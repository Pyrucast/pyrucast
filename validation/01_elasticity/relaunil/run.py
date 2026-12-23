"""relaunil — three parallel cantilever beams tied by unilateral relations with a gap.

Problem: three beams of 50 m, parallel to x and 3 m apart along y, are clamped
at x = 0. Two forces P pinch the outer beams at x = 20 m, P growing from 20 to
200 N in ten levels. Five relations between two facing points keep the
distance between the beams from shrinking by more than 0.01 m: top and middle
beams at x = 10, 30 and 50 m (relations 1, 2 and 3), middle and bottom beams at
x = 10 and 30 m (relations 4 and 5). A closed relation pushes the two beams
apart. Reference (the `.dgibi` file): the reaction of relation 2 at the ten
levels.

Mesh: the `.dgibi` file's — 5 beam elements of 10 m on each beam.

Running::

    python validation/01_elasticity/relaunil/run.py
"""

import os

import pyrucast as pc

E, NU = 1e8, 0.1
RADIUS, THICKNESS = 0.45, 0.1  # of the section
SECTION = 6.0 * RADIUS * THICKNESS
INERTIA = 2.5 * RADIUS**3 * THICKNESS
FORCE = 20.0  # N, added at each level
GAP = 0.01  # m, by which two facing points may come closer
# The reactions of relation 2 at the ten levels, listed in the `.dgibi` file.
LTEST = [6.1718, 18.209, 28.580, 38.950, 49.321, 59.691, 69.548, 76.821, 84.094, 91.366]


def main(out: str | None = None) -> dict[str, float]:
    coords = pc.Coords(3)
    # The nodes of each beam, at x = 0, 10, 20, 30, 40 and 50 m.
    top, middle, bottom = (
        [coords.add_node([10.0 * i, y, 0.0]) for i in range(6)] for y in (6.0, 3.0, 0.0)
    )
    beams = pc.Mesh(coords, "SEG2")
    for nodes in (top, middle, bottom):
        for i in range(5):
            beams.unit().add_cell([nodes[i], nodes[i + 1]])
    on = pc.mesh.poi1_from_nodes
    clamped = on([top[0], middle[0], bottom[0]])
    every_node = on(top + middle + bottom)

    beam = pc.model.bernoulli(pc.FiniteElementSpace(beams, interpolation="HERMITE3"))
    # Relation r: u_y(above[r]) − u_y(below[r]) ≥ −GAP.
    above = [top[1], top[3], top[5], middle[1], middle[3]]
    below = [middle[1], middle[3], middle[5], bottom[1], bottom[3]]
    gaps = pc.model.mpc(
        [(on(above), "u_y", 1.0), (on(below), "u_y", -1.0)], beam, sense=">="
    )
    model = (
        beam
        | pc.model.dirichlet(clamped, beam, "u_x")
        | pc.model.dirichlet(clamped, beam, "u_y")
        | pc.model.dirichlet(clamped, beam, "r_z")
        | pc.model.dirichlet(every_node, beam, "u_z")
        | pc.model.dirichlet(every_node, beam, "r_x")
        | pc.model.dirichlet(every_node, beam, "r_y")
        | gaps
    )
    materials = pc.element_field.material_field(
        model,
        [
            ("E", E),
            ("G", E / (2.0 * (1.0 + NU))),
            ("A", SECTION),
            ("I_y", INERTIA),
            ("I_z", INERTIA),
            ("J", 2.0 * INERTIA),
        ],
    )
    stiffness = pc.matrix.stiffness(model, materials)

    pinch = pc.NodeField(on([top[2], bottom[2]]), ["f_y"])
    pinch[0].set_value(top[2], "f_y", -FORCE)
    pinch[0].set_value(bottom[2], "f_y", FORCE)
    limits = gaps.constraint_rhs_by_index([(r, -GAP) for r in range(5)])
    multipliers = [gaps.multiplier_mesh().node(0, r, 0) for r in range(5)]

    # reactions[r][level]: the force of relation r + 1 on its upper beam;
    # distances[level]: u_y(top) − u_y(middle) at x = 50 m, relation 3.
    reactions = [[] for _ in range(5)]
    distances = []
    for level in range(1, 11):
        u = pc.solver.solve(stiffness, (level * pinch) | limits)
        for r in range(5):
            reactions[r].append(-u.value(multipliers[r], "lambda"))
        distances.append(u.value(top[5], "u_y") - u.value(middle[5], "u_y"))

    if out:
        pc.SubEvolution(list(zip(range(1, 11), reactions[1]))).plot(
            x_label="load level",
            y_label="reaction (N)",
            title="relaunil — reaction of relation 2",
            save=os.path.join(out, "reaction_2.svg"),
        )
    return {
        "max_gap": max(abs(a - b) / a for a, b in zip(LTEST, reactions[1])),
        "r2_1": reactions[1][0],
        "r2_2": reactions[1][1],
        "r2_7": reactions[1][6],
        "r2_10": reactions[1][9],
        "r3_1": reactions[2][0],
        "d3_2": distances[1],
        "r5_1": reactions[4][0],
        "r1_10": reactions[0][9],
        "r4_10": reactions[3][9],
    }


if __name__ == "__main__":
    print(main("."))
