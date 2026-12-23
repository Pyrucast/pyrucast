"""gdep2ma — a door turned about its hinge, in large rotations.

Problem: a door of width 4, height 10 and thickness 1, elastic (E = 10 000,
ν = 0.3), lies in the plane z = 0. Its hinge, the edge y = z = 0, is held; the
displacements imposed on the opposite edge, y = 10 and z = 0, are those of a
rotation about the hinge, 45° in two equal steps.
Reference: the whole door follows the rotation, so there is no stress, and the
free corner (0, 10, 1) goes where the rotation takes it.

The law reads the Green-Lagrange strain, which a rotation leaves at zero.

Mesh: the `.dgibi` file's — 2 × 4 rectangles cut into TRI3, extruded into one
layer of PENTA6.

Running::

    python validation/01_elasticity/gdep2ma/run.py
"""

import math
import os

import pyrucast as pc

E, NU = 10_000.0, 0.3
WIDTH, HEIGHT, THICKNESS = 4.0, 10.0, 1.0
ANGLE = math.radians(11.25)  # rotation per unit time
TIMES = [0.0, 2.0, 4.0]


def main(out: str | None = None) -> dict[str, float]:
    coords = pc.Coords(3)
    pa = coords.add_node([0.0, 0.0, 0.0])
    pb = coords.add_node([WIDTH, 0.0, 0.0])
    hinge = pc.mesh.line(pa, pb, 2)
    face = pc.mesh.extrude(hinge, [0.0, HEIGHT, 0.0], 4, element_type="TRI3")
    door = pc.mesh.extrude(face, [0.0, 0.0, THICKNESS], 1)
    edge = pc.mesh.points_on_line(door, [0.0, HEIGHT, 0.0], [WIDTH, HEIGHT, 0.0])
    corner = door.nearest_node([0.0, HEIGHT, THICKNESS])

    fes = pc.FiniteElementSpace(door)
    law = pc.model.elasticity(fes, "full_3d", strain_measure="green_lagrange")
    turn_y = pc.model.dirichlet(edge, law, "u_y")
    turn_z = pc.model.dirichlet(edge, law, "u_z")
    model = (
        law
        | turn_y
        | turn_z
        | pc.model.dirichlet(pc.mesh.poi1_from_nodes([pa]), law, "u_x")
        | pc.model.dirichlet(hinge, law, "u_y")
        | pc.model.dirichlet(hinge, law, "u_z")
    )
    materials = pc.element_field.material_field(model, [("E", E), ("nu", NU)])

    # The rotation of the edge, given at every unit of time as in the `.dgibi` file.
    unit_y = pc.NodeField(turn_y.multiplier_mesh(), ["imposed"]) + 1.0
    unit_z = pc.NodeField(turn_z.multiplier_mesh(), ["imposed"]) + 1.0
    rotation = []
    for i in range(11):
        u_y = HEIGHT * (math.cos(i * ANGLE) - 1.0)
        u_z = HEIGHT * math.sin(i * ANGLE)
        rotation.append((float(i), (unit_y * u_y) | (unit_z * u_z)))
    data = {
        "model": model,
        "times": TIMES,
        "materials": materials,
        "loads": pc.Evolution(rotation, abscissa_type="t"),
        "precision": 1e-8,
    }
    pc.stepping.step_by_step(data)

    last = data["results"][-1]
    displacement = last["displacement"]
    gradient = pc.element_field.deformation(displacement, fes, "gradient")
    stress = pc.element_field.stress_measure(last["behaviour"], gradient, "cauchy")

    if out:
        # The copy has its own nodes, which the displacement does not move.
        closed = pc.mesh.copy(door)
        turned = coords.add_config("turned")
        pc.coords.displace_from(displacement, coords.active, turned)
        with coords.in_config(turned):
            (closed | door).plot(
                view=(45.0, 20.0, 1.0),
                title="gdep2ma — the door at t = 0 and turned by 45° at t = 4",
                save=os.path.join(out, "door.svg"),
            )
    return {
        "stress_abs": stress.abs().max(),
        "uy_corner": displacement.value(corner, "u_y"),
        "uz_corner": displacement.value(corner, "u_z"),
    }


if __name__ == "__main__":
    print(main("."))
