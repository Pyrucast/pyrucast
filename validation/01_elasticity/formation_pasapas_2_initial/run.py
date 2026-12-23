"""formation_pasapas_2_initial — a plate with a deep notch, pulled step by step, TRI6.

Problem: a square plate of side 1 m, in plane stress, has a V-shaped notch that goes from
the middle of its upper side down to its centre. The notch is 0.1 m wide at the top and ends
with an arc of circle of radius 5.6 mm. The left side is held along x, the right side is
pulled by 25 mm, little by little; the material is elastic.
Reference: a converged solution, computed for this case on finer and finer meshes with
pyrucast and with Cast3M. No published value is used.

Compared: the force that pulls the plate, the opening of the notch at the upper side, the
stretch and the stress at the bottom of the notch, the stress on the lower side facing it.

Mesh and times: the nodes of the contour are those of the `.dgibi` file, with cells from
4 mm at the bottom of the notch to 0.1 m on the outer sides; the inside is a free mesh of
TRI6. The 19 steps of the file.

Running::

    python validation/01_elasticity/formation_pasapas_2_initial/run.py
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
E, NU = 210e9, 0.3  # Pa, -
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
    plate = pc.mesh.to_quadratic(pc.mesh.triangulate_surface(contour, "TRI3"))
    # The middle nodes of the arc are on its chords: put them on the arc.
    arc = pc.mesh.arc(p5, centre, p6, N_ARC, "SEG3")
    for i in range(N_ARC):
        middle = arc.node(0, i, 2).position()
        plate.nearest_node(middle).set_position(middle)

    left = pc.mesh.points_on_line(plate, [0.0, 0.0], [0.0, SIDE])
    right = pc.mesh.points_on_line(plate, [SIDE, 0.0], [SIDE, SIDE])
    elasticity = pc.model.elasticity(pc.FiniteElementSpace(plate), "plane_stress")
    pull = pc.model.dirichlet(right, elasticity, "u_x")
    model = (
        elasticity
        | pc.model.dirichlet(left, elasticity, "u_x")
        | pc.model.dirichlet(pc.mesh.poi1_from_nodes([p1, p2]), elasticity, "u_y")
        | pull
    )
    imposed = pc.NodeField(pull.multiplier_mesh(), ["imposed"])
    data = {
        "model": model,
        "times": TIMES,
        "materials": pc.element_field.material_field(model, [("E", E), ("nu", NU)]),
        "loads": pc.Evolution(
            [(0.0, imposed + 0.0), (1.0, imposed + PULL)], abscissa_type="t"
        ),
    }
    pc.stepping.step_by_step(data)
    results = data["results"]
    # The force of the right side on the plate, per metre of thickness.
    forces = [record["reactions"].restrict(right).sum("f_x") for record in results[1:]]

    u = results[-1]["displacement"]
    stress = 1e-9 * pc.node_field.to_nodes(results[-1]["behaviour"]["sigma_xx"])  # GPa
    # The two nodes of the arc on either side of the bottom of the notch.
    before, after = arc.node(0, 1, 0).position(), arc.node(0, 1, 1).position()
    gauge_right, gauge_left = plate.nearest_node(before), plate.nearest_node(after)
    stretch = u.value(gauge_right, "u_x") - u.value(gauge_left, "u_x")
    bottom = plate.nearest_node([x, y - RADIUS])
    facing = plate.nearest_node([x, 0.0])

    if out:
        near = pc.mesh.points_in_sphere(plate, [x, y - RADIUS], 0.05)
        pc.mesh.elements_on(plate, near).plot(
            title="formation_pasapas_2_initial — sigma_xx at the bottom of the notch (GPa)",
            field=stress,
            component="sigma_xx",
            cmap="viridis",
            view=(0.0, 90.0, 1.0),  # facing the plate
            save=os.path.join(out, "sigma_xx.svg"),
        )
    return {
        "force_half": 1e-9 * forces[TIMES.index(0.5) - 1],
        "force": 1e-9 * forces[-1],
        "opening": 1e3 * (u.value(p4, "u_x") - u.value(p7, "u_x")),
        "stretch": 1e2 * stretch / (before[0] - after[0]),
        "stress_bottom": stress.value(bottom, "sigma_xx"),
        "stress_facing": stress.value(facing, "sigma_xx"),
    }


if __name__ == "__main__":
    print(main("."))
