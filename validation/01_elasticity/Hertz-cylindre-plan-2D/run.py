"""Hertz-cylindre-plan-2D — a steel half cylinder pressed on an aluminium block.

Problem: a half cylinder of radius 50 mm (E = 210 GPa) rests on a block (E =
70 GPa) 150 mm wide and 37.5 mm deep, held at its bottom and on its sides, both
in plane strain. A force of 70 MN/m pushes the flat top of the cylinder, which
stays horizontal. Nothing rubs: the two bodies touch at one point at first,
then over a strip whose width is part of the solution.

Reference: Hertz's theory of a cylinder on a half-plane, F being the force per
unit length and 1/E* = (1 − ν²)/E_cylinder + (1 − ν²)/E_block. The contact strip
has a half-width b = √(4FR/(πE*)), and its pressure is p(x) = p_max·√(1 − (x/b)²)
with p_max = √(FE*/(πR)).

The contact is computed twice: with the nodes of the cylinder kept out of the
block (master - slave), then also with the nodes of the block kept out of the
cylinder (symmetric). The displacements are small, as in Hertz's theory.

Mesh: QUA4, with the `.dgibi` file's nodes on every side: segments of 1 mm on the
cylinder and 0.7 mm on the block where they touch, growing away from there. The
inside of the cylinder is paved by pyrucast.

Running::

    python validation/01_elasticity/Hertz-cylindre-plan-2D/run.py
"""

import itertools
import math
import os

import pyrucast as pc

RADIUS = 0.05  # m
HALF_WIDTH, DEPTH = 1.5 * RADIUS, 0.75 * RADIUS  # of the block, m
SIZE_CYLINDER, SIZE_BLOCK = 1e-3, 0.7e-3  # segments where the bodies touch, m
E_CYLINDER, E_BLOCK, NU = 210e9, 70e9, 0.3  # Pa, Pa, —
FORCE = 70e6  # N/m


def fractions(length: float, first: float, last: float) -> list[float]:
    """Where the nodes of a line sit, from 0 to 1: its segments grow in a
    constant ratio from about ``first`` to about ``last``, as Cast3M's do."""
    if first == last:
        n = round(length / first)
        return [i / n for i in range(n + 1)]
    ratio = math.exp((last - first) / length)
    n = round(math.log(last / first) / math.log(ratio))
    return [(ratio**i - 1.0) / (ratio**n - 1.0) for i in range(n + 1)]


def polyline(nodes: list[pc.Node]) -> pc.Mesh:
    """The SEG2 line through ``nodes``."""
    line = pc.Mesh(nodes[0].coords(), "SEG2")
    for a, b in itertools.pairwise(nodes):
        line.unit().add_cell([a, b])
    return line


def pressure(forces: pc.NodeField, line: pc.Mesh, body: pc.Model) -> pc.NodeField:
    """The contact pressure at the nodes of ``line``: the force of each node over
    half the length of the segments around it, the force of a unit pressure."""
    unit = pc.model.flux(pc.FiniteElementSpace(line), body, "f_y")
    lengths = pc.node_field.external_forces(
        unit, pc.element_field.material_field(unit, [("phi_f_y", 1.0)])
    )
    return forces.restrict(line)["f_y"] / lengths.restrict(line)


def main(out: str | None = None) -> dict[str, float]:
    coords = pc.Coords(2)

    # The cylinder: its lowest point, its centre, and the lines that bound its halves.
    lowest = coords.add_node([0.0, 0.0])
    centre = coords.add_node([0.0, RADIUS])
    quarter = 0.5 * math.pi
    angles = [
        quarter * t
        for t in fractions(quarter * RADIUS, SIZE_CYLINDER, 2.0 * SIZE_CYLINDER)[1:]
    ]
    right, left = (
        [lowest]
        + [
            coords.add_node([side * RADIUS * math.sin(a), RADIUS * (1.0 - math.cos(a))])
            for a in angles
        ]
        for side in (1.0, -1.0)
    )
    axis = [
        coords.add_node([0.0, RADIUS * t])
        for t in fractions(RADIUS, SIZE_CYLINDER, 2.0 * SIZE_CYLINDER)[1:-1]
    ]
    top_right = [
        coords.add_node([RADIUS * t, RADIUS])
        for t in fractions(RADIUS, 2.0 * SIZE_CYLINDER, 2.0 * SIZE_CYLINDER)[1:-1]
    ]
    top_left = [
        coords.add_node([-RADIUS * t, RADIUS])
        for t in fractions(RADIUS, 2.0 * SIZE_CYLINDER, 4.0 * SIZE_CYLINDER)[1:-1]
    ]
    right_half = polyline(right + top_right[::-1] + [centre] + axis[::-1] + [lowest])
    left_half = polyline([lowest] + axis + [centre] + top_left + left[::-1])
    cylinder = pc.mesh.pave_surface(right_half, "QUA4") | pc.mesh.pave_surface(
        left_half, "QUA4"
    )
    # From left to right: its normal points down, toward the block.
    arc = polyline(left[::-1] + right[1:])
    top = polyline([right[-1]] + top_right[::-1] + [centre] + top_left + [left[-1]])

    # The block, row by row from its upper face.
    xs = [HALF_WIDTH * t for t in fractions(HALF_WIDTH, SIZE_BLOCK, 2.0 * SIZE_BLOCK)]
    xs = [-x for x in xs[:0:-1]] + xs
    rows = [
        [coords.add_node([x, -DEPTH * t]) for x in xs]
        for t in fractions(DEPTH, SIZE_BLOCK, 2.0 * SIZE_BLOCK)
    ]
    block = pc.Mesh(coords, "QUA4")
    for upper, lower in itertools.pairwise(rows):
        for i in range(len(xs) - 1):
            block.unit().add_cell([lower[i], lower[i + 1], upper[i + 1], upper[i]])
    # From right to left: its normal points up, toward the cylinder.
    face = polyline(rows[0][::-1])

    steel = pc.model.elasticity(pc.FiniteElementSpace(cylinder), "plane_strain")
    aluminium = pc.model.elasticity(pc.FiniteElementSpace(block), "plane_strain")
    bodies = steel | aluminium
    # The top of the cylinder stays horizontal: every node follows the centre. The
    # contact leaves the cylinder free along x: the centre is held.
    others = top_right + top_left + [right[-1], left[-1]]
    level = pc.model.mpc(
        [
            (pc.mesh.poi1_from_nodes(others), "u_y", 1.0),
            (pc.mesh.poi1_from_nodes([centre] * len(others)), "u_y", -1.0),
        ],
        bodies,
    )
    bottom = pc.mesh.poi1_from_nodes(rows[-1])
    sides = pc.mesh.poi1_from_nodes([row[i] for row in rows for i in (0, -1)])
    supports = (
        level
        | pc.model.dirichlet(pc.mesh.poi1_from_nodes([centre]), steel, "u_x")
        | pc.model.dirichlet(bottom, aluminium, "u_y")
        | pc.model.dirichlet(sides, aluminium, "u_x")
    )
    push = pc.model.flux(pc.FiniteElementSpace(top), steel, "f_y")
    materials = (
        pc.element_field.material_field(steel, [("E", E_CYLINDER), ("nu", NU)])
        | pc.element_field.material_field(aluminium, [("E", E_BLOCK), ("nu", NU)])
        | pc.element_field.material_field(push, [("phi_f_y", -FORCE / (2.0 * RADIUS))])
    )

    out_of_block = pc.model.contact(arc, face, bodies)
    out_of_cylinder = pc.model.contact(face, arc, bodies)
    x_squared = pc.node_field.positions(face, ["X"]).rename_component("X", "f_y") ** 2
    values, profiles = {}, []
    for name, contact in (
        ("mesc", out_of_block),
        ("syme", out_of_block | out_of_cylinder),
    ):
        model = bodies | supports | contact
        # The load, and the initial gap the contact carries.
        loads = pc.node_field.external_forces(model | push, materials)
        u = pc.solver.solve(pc.matrix.stiffness(model, materials), loads)
        forces = -pc.node_field.internal_forces(
            contact, pc.element_field.initial_state(contact, materials), u, materials
        )
        on_cylinder = pressure(forces, arc, bodies)
        # The mean of x² under Hertz's pressure is b²/4.
        on_face = forces.restrict(face)["f_y"]
        mean = (on_face * x_squared).sum("f_y") / on_face.sum("f_y")
        values |= {
            f"p_cylinder_{name}": on_cylinder.max("f_y"),
            f"p_block_{name}": -pressure(forces, face, bodies).min("f_y"),
            f"b_{name}": 2.0 * math.sqrt(mean) * 1e3,
            f"uy_{name}": u.value(centre, "u_y") * 1e3,
        }
        profiles.append(on_cylinder)

    if out:
        compliance = (1.0 - NU**2) / E_CYLINDER + (1.0 - NU**2) / E_BLOCK
        b = math.sqrt(4.0 * FORCE * RADIUS * compliance / math.pi)
        p_max = 2.0 * FORCE / (math.pi * b)
        curves = pc.Evolution.empty()
        for profile in profiles:
            curves = curves | pc.SubEvolution(
                [
                    (node.position()[0] * 1e3, profile.value(node, "f_y") * 1e-9)
                    for node in left[::-1] + right[1:]
                    if abs(node.position()[0]) < 1.5 * b
                ]
            )
        curves = curves | pc.SubEvolution(
            [
                (i / 50.0 * b * 1e3, p_max * math.sqrt(1.0 - (i / 50.0) ** 2) * 1e-9)
                for i in range(-50, 51)
            ]
        )
        curves.plot(
            x_label="x (mm)",
            y_label="p (GPa)",
            title="contact pressure on the cylinder "
            "(zone 0: master - slave; 1: symmetric; 2: Hertz)",
            save=os.path.join(out, "pressure.svg"),
        )
    return values


if __name__ == "__main__":
    print(main("."))
