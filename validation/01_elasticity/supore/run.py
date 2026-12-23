"""supore — ribbed bracket pushed up against a plane that can only push back.

Problem: a large plate at z = 0 and a small one at z = 500 mm are joined by vertical
ribs. A pressure pushes the large plate up. The small plate comes against a rigid plane
it cannot cross, u_z ≤ 0, but may leave: nothing else holds the bracket vertically. A
quarter is meshed, with two planes of symmetry, x = 0 and y = 0.
Reference: the balance of the forces, node by node (the criterion of the `.dgibi` file)
and as a whole, the plane carrying the resultant of the pressure.

Mesh: TRI3 thin shells (DKT), the divisions of the `.dgibi` file along the sides of each
face, about as many triangles inside.

Running::

    python validation/01_elasticity/supore/run.py
"""

import math
import os

import pyrucast as pc

E, NU = 2e4, 0.3
PRESSURE = 0.0619  # upwards, on the large plate
DENSITY = 19.13  # length of the elements along the sides of the faces
# Size asked inside the faces: it gives about as many triangles as Cast3M.
SIZE = 1.4 * DENSITY
P1, P2, P3 = (0.0, 0.0, 0.0), (700.0, 0.0, 0.0), (700.0, 200.0, 0.0)
P4, P5, P6 = (700.0, 750.0, 0.0), (0.0, 750.0, 0.0), (0.0, 200.0, 0.0)
P7, P8, P9 = (212.0, 200.0, 0.0), (0.0, 0.0, 500.0), (212.0, 0.0, 500.0)
P10, P11 = (212.0, 200.0, 500.0), (212.0, 300.0, 500.0)
P12, P13 = (0.0, 300.0, 500.0), (0.0, 200.0, 500.0)
# Each part: its thickness and its faces, given by their corners.
PARTS = [
    # The large plate.
    (20.0, [(P1, P2, P3, P7, P6), (P3, P4, P7), (P7, P4, P5, P6)]),
    # The small plate.
    (20.0, [(P8, P9, P10, P13), (P13, P10, P11, P12)]),
    # The ribs inside the quarter.
    (15.0, [(P6, P7, P10, P13), (P7, P3, P10), (P7, P4, P10)]),
    # The rib cut by the plane x = 0: half its thickness.
    (7.5, [(P1, P6, P13, P8), (P6, P5, P12, P13)]),
]


def main(out: str | None = None) -> dict[str, float]:
    coords = pc.Coords(3)

    def face(corners):
        nodes = [coords.add_node(list(corner)) for corner in corners]
        contour = pc.Mesh.empty()
        for i, a in enumerate(corners):
            j = (i + 1) % len(corners)
            n = round(math.dist(a, corners[j]) / DENSITY)
            contour = contour | pc.mesh.line(nodes[i], nodes[j], n)
        return pc.mesh.triangulate_surface(pc.mesh.consolidate(contour), "TRI3", SIZE)

    # One zone per part, in the order of PARTS.
    bracket = pc.Mesh.empty()
    for _, faces in PARTS:
        part = pc.Mesh.empty()
        for corners in faces:
            part = part | face(corners)
        bracket = bracket | pc.mesh.consolidate(part)
    bracket = pc.mesh.merge_nodes(bracket, 1e-3)
    small_plate = bracket[1:2].to_poi1()
    on_x0 = bracket[3:4].to_poi1()  # the nodes of the rib of the plane x = 0
    on_y0 = pc.mesh.points_on_plane(bracket, list(P1), [0.0, 1.0, 0.0])

    fes = pc.FiniteElementSpace(bracket)
    shell = pc.model.shell(fes, "kirchhoff")
    pressure = pc.model.flux(fes[0:1], shell, "f_z")
    plane = pc.model.dirichlet(small_plate, shell, "u_z", sense="<=")
    both = pc.mesh.consolidate(on_x0 | on_y0)
    model = (
        shell
        | pressure
        | plane
        | pc.model.dirichlet(on_x0, shell, "u_x")
        | pc.model.dirichlet(on_x0, shell, "r_y")
        | pc.model.dirichlet(on_y0, shell, "u_y")
        | pc.model.dirichlet(on_y0, shell, "r_x")
        | pc.model.dirichlet(both, shell, "r_z")
    )
    materials = pc.element_field.material_field(pressure, [("phi_f_z", PRESSURE)])
    for i, (thickness, _) in enumerate(PARTS):
        materials = materials | pc.element_field.material_field(
            shell[i : i + 1], [("E", E), ("nu", NU), ("h", thickness)]
        )

    load = pc.node_field.external_forces(model, materials)
    stiffness = pc.matrix.stiffness(model, materials)
    u = pc.solver.solve(stiffness, load, method="ldlt")

    # What the bracket and its supports carry, minus the load, at every node.
    carried = (stiffness * u).filter_components(shell.dual_vars())
    residual = carried - load.restrict_like(carried)
    u_plate = u.restrict(small_plate)
    corner, free_corner = (bracket.nearest_node(list(p)) for p in (P4, P11))

    if out:
        outline = pc.Mesh(coords, "SEG2")
        for _, faces in PARTS:
            for corners in faces:
                nodes = [bracket.nearest_node(list(corner)) for corner in corners]
                for a, b in zip(nodes, nodes[1:] + nodes[:1], strict=True):
                    outline.unit().add_cell([a, b])
        outline.set_face_color((30, 60, 120)).plot(
            view=(35.0, 25.0, 1.0),
            title="supore — outline of the faces of the quarter",
            save=os.path.join(out, "outline.svg"),
        )
        bracket[1:2].plot(
            field=u,
            component="u_z",
            view=(0.0, 90.0, 1.0),  # from above
            title="supore — u_z of the small plate: zero where it touches the plane",
            smooth=1,
            save=os.path.join(out, "small_plate.svg"),
        )
    return {
        "residual": residual.abs().max(),
        # The multiplier is the push of the bracket on the plane.
        "reaction": -u.restrict(plane.multiplier_mesh()).sum("lambda"),
        "uz_plate_max": u_plate.max("u_z"),
        "uz_max": u.max("u_z"),
        "uz_P4": u.value(corner, "u_z"),
        "uz_P11": u.value(free_corner, "u_z"),
        "energy": 0.5 * pc.measure.xty(load, u, [("f_z", "u_z")]),
    }


if __name__ == "__main__":
    print(main("."))
