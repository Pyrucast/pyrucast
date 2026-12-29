"""formation_pasapas_2_solution — a notched plate that breaks cell by cell, TRI6.

Problem: a square plate of side 1 m, in plane stress, has a V-shaped notch that goes from
the middle of its upper side down to its centre. The left side is held along x, the right
side is pulled by 25 mm, little by little; the material is elastic. After each step, the
cells where the first principal stress, averaged on the cell, reaches 10 GPa are taken out
of the model: a crack goes down from the notch, and the force ends up falling.
Reference: before the first cell breaks, the converged solution of
`formation_pasapas_2_initial`; afterwards, two exact properties of the solution. The two
sides pull with the same force, and the last force is that of a plate cut beforehand and
pulled in one go, since the material is elastic.

Compared: the force that pulls the plate, before and after the first cell breaks, the
stress that breaks this cell, the broken area, the depth of the crack.

Mesh and times: the nodes of the contour are those of the `.dgibi` file; the inside is a
free mesh of TRI6, whose size gives as many cells along the crack as in Cast3M. The 19
steps of the file.

Running::

    python validation/01_elasticity/formation_pasapas_2_solution/run.py
"""

import math
import os

import pyrucast as pc

SIDE = 1.0  # m
CENTRE = (0.5, 0.5)  # m, of the plate and of the arc
NOTCH_WIDTH = 0.1  # m, at the upper side
ARC_X, ARC_Y = 0.005, -0.0025  # m, from the centre to the right end of the arc
RADIUS = math.hypot(ARC_X, ARC_Y)
N_SIDE, N_TOP, N_FLANK, N_ARC = 10, 5, 15, 3  # cells
GROWTH = 1.2068622  # from one cell of a flank to the next one, going up, as in Cast3M
SIZE = 0.045  # m, of the cells inside
E, NU = 210e9, 0.3  # Pa, -
LIMIT = 10e9  # Pa, first principal stress averaged on a cell
PULL = 0.025  # m
TIMES = [0.0] + [i / 20 for i in range(2, 21)]


def graded_line(start: pc.Node, end: pc.Node, n: int, growth: float) -> pc.Mesh:
    """A line of ``n`` SEG2, each ``growth`` times longer than the one before."""
    coords = start.coords()
    (xa, ya), (xb, yb) = start.position(), end.position()
    nodes = [start]
    for i in range(1, n):
        part = (growth**i - 1.0) / (growth**n - 1.0)
        nodes.append(coords.add_node([xa + part * (xb - xa), ya + part * (yb - ya)]))
    nodes.append(end)
    line = pc.Mesh(coords, "SEG2")
    for i in range(n):
        line[0].add_cell([nodes[i], nodes[i + 1]])
    return line


def mean_by_cell(field: pc.ElementField) -> pc.ElementField:
    """The mean of ``field`` over each cell, one value per cell."""
    # One space for both integrals: two fields are divided on the same space only.
    centres = pc.FiniteElementSpace(field.support().mesh(), quadrature="REDUCED")
    areas = (field * 0.0 + 1.0).cell_integral(centres)
    return field.cell_integral(centres) / areas


def break_cells(data: dict, state) -> dict | None:
    """After each step: go on without the cells whose stress reaches the limit."""
    model = data["model"]
    stress = mean_by_cell(model.principal_stress(state.behaviour)["sigma_1"])
    if stress.max() < LIMIT:
        return None
    laws = model.exclude("constraint").restrict(stress.select(lt=LIMIT))
    return {
        "model": laws | model.filter("constraint"),
        "materials": data["materials"].restrict(laws.fespace()),
    }


def main(out: str | None = None) -> dict[str, float]:
    # The points, named as in the `.dgibi` file.
    coords = pc.Coords(2)
    x, y = CENTRE
    p1 = coords.add_node([0.0, 0.0])
    p2 = coords.add_node([SIDE, 0.0])
    p3 = coords.add_node([SIDE, SIDE])
    p4 = coords.add_node([x + NOTCH_WIDTH / 2, SIDE])
    p5 = coords.add_node([x + ARC_X, y + ARC_Y])
    p6 = coords.add_node([x - ARC_X, y + ARC_Y])
    p7 = coords.add_node([x - NOTCH_WIDTH / 2, SIDE])
    p8 = coords.add_node([0.0, SIDE])
    centre = coords.add_node([x, y])
    contour = pc.mesh.consolidate(
        pc.mesh.line(p1, p2, N_SIDE)
        | pc.mesh.line(p2, p3, N_SIDE)
        | pc.mesh.line(p3, p4, N_TOP)
        | graded_line(p4, p5, N_FLANK, 1.0 / GROWTH)
        | pc.mesh.arc(p5, centre, p6, N_ARC)
        | graded_line(p6, p7, N_FLANK, GROWTH)
        | pc.mesh.line(p7, p8, N_TOP)
        | pc.mesh.line(p8, p1, N_SIDE)
    )
    plate = pc.mesh.to_quadratic(pc.mesh.triangulate_surface(contour, "TRI3", SIZE))
    # The middle nodes of the arc are on its chords: put them on the arc.
    arc = pc.mesh.arc(p5, centre, p6, N_ARC, "SEG3")
    for i in range(N_ARC):
        middle = arc.node(0, i, 2).position()
        plate.nearest_node(middle).set_position(middle)

    left = pc.mesh.points_on_line(plate, [0.0, 0.0], [0.0, SIDE])
    right = pc.mesh.points_on_line(plate, [SIDE, 0.0], [SIDE, SIDE])
    elasticity = pc.model.elasticity(pc.FiniteElementSpace(plate), "plane_stress")
    pull = pc.model.dirichlet(right, elasticity, "u_x")
    supports = (
        pc.model.dirichlet(left, elasticity, "u_x")
        | pc.model.dirichlet(pc.mesh.poi1_from_nodes([p1, p2]), elasticity, "u_y")
        | pull
    )
    model = elasticity | supports
    materials = pc.element_field.material_field(model, [("E", E), ("nu", NU)])
    imposed = pc.NodeField(pull.multiplier_mesh(), ["imposed"])
    data = {
        "model": model,
        "times": TIMES,
        "materials": materials,
        "loads": pc.Evolution(
            [(0.0, imposed + 0.0), (1.0, imposed + PULL)], abscissa_type="t"
        ),
        "hooks": {"after_step": break_cells},
    }
    pc.stepping.step_by_step(data)
    results = data["results"]
    # The forces of the two sides on the plate, per metre of thickness.
    pulling = [0.0]
    for record in results[1:]:
        pulling.append(record["reactions"].restrict(right).sum("f_x"))
    holding = results[-1]["reactions"].restrict(left).sum("f_x")

    # The cells the last step was solved on, and those broken before it.
    standing = results[-1]["behaviour"].support().mesh()
    broken = pc.mesh.difference(plate, standing)
    one = pc.ElementField(pc.FiniteElementSpace(broken), [("one", 1.0)])

    # The same plate, cut beforehand and pulled in one go.
    laws = elasticity.restrict(standing)
    kept_materials = materials.restrict(laws.fespace())
    stiffness = pc.matrix.stiffness(laws | supports, kept_materials)
    u = pc.solver.solve(stiffness, imposed + PULL)
    forces = pc.matrix.stiffness(laws, kept_materials) * u
    in_one_go = forces.restrict(right).sum("f_x")

    if out:
        curve = [
            (1e3 * PULL * t, 1e-9 * f) for t, f in zip(TIMES, pulling, strict=True)
        ]
        pc.Evolution(curve, abscissa_type="u", ordinate_type="F").plot(
            x_label="displacement of the right side (mm)",
            y_label="force (GN)",
            title="formation_pasapas_2_solution — force that pulls the plate",
            save=os.path.join(out, "force.svg"),
        )
        last = results[-1]["behaviour"].restrict(laws.fespace())
        stress = 1e-9 * laws.principal_stress(last)  # GPa
        near = pc.mesh.points_in_sphere(standing, [x, 0.3], 0.25)
        pc.mesh.elements_on(standing, near).plot(
            title="formation_pasapas_2_solution — first principal stress at t = 1 (GPa)",
            field=pc.node_field.to_nodes(stress),
            component="sigma_1",
            cmap="viridis",
            view=(0.0, 90.0, 1.0),  # facing the plate
            save=os.path.join(out, "crack.svg"),
        )
    # The last step solved on the whole plate, after which the first cell breaks.
    first = TIMES.index(0.25)
    principal = elasticity.principal_stress(results[first]["behaviour"])
    first_stress = mean_by_cell(principal["sigma_1"])
    return {
        "force_intact": 1e-9 * pulling[first],
        "balance": 1e-9 * (pulling[-1] + holding),
        "force_ratio": pulling[-1] / in_one_go,
        "stress_first": 1e-9 * first_stress.max(),
        "force_half": 1e-9 * pulling[TIMES.index(0.5)],
        "force_late": 1e-9 * pulling[TIMES.index(0.75)],
        "force_end": 1e-9 * pulling[-1],
        "broken_area": 1e4 * pc.measure.integral(one, "one"),
        "crack_depth": 1e3 * (y - RADIUS - pc.node_field.positions(broken).min("Y")),
    }


if __name__ == "__main__":
    print(main("."))
