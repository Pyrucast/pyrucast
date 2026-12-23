"""vibr14_3d — eigenfrequencies of a thin orthotropic tube clamped at both ends.

Problem: a tube 0.3048 m long, of outer radius 76.2 mm and 0.254 mm thick, is
held at both ends (no displacement, free rotations). Its material is
orthotropic, ten times stiffer along a fibre that winds around the tube at 30°
from the axis. Each eigenfrequency is double: the tube has no preferred
diameter, so a mode turned about the axis is a mode too. Reference: the number
of waves around the tube of the first four pairs of modes, 6, 7, 5 and 8, found
by the `.dgibi` file and by an axisymmetric model with Fourier harmonics.

Mesh: the `.dgibi` file's — 256 divisions around the tube and 20 along it, each
quadrangle cut into two TRI3.

Running::

    python validation/12_dynamics/vibr14_3d/run.py
"""

import math
import os

import pyrucast as pc

LENGTH, THICKNESS, OUTER_RADIUS = 0.3048, 0.254e-3, 0.0762  # m
RADIUS = OUTER_RADIUS - THICKNESS / 2.0  # of the mid-surface
E_1, NU_12, RHO = 206e9, 0.3, 7850.0
E_2 = E_1 / 10.0
G_12 = E_2 / (2.0 * (1.0 + NU_12))
FIBRE_ANGLE = math.radians(30.0)  # from the axis of the tube
N_AROUND, N_ALONG = 256, 20
N_PAIRS = 4
ORIGIN, AXIS = [0.0, 0.0, 0.0], [0.0, 1.0, 0.0]


def main(out: str | None = None) -> dict[str, float]:
    coords = pc.Coords(3)
    bottom = coords.add_node([RADIUS, 0.0, 0.0])
    top = coords.add_node([RADIUS, LENGTH, 0.0])
    tube = pc.mesh.revolve(
        pc.mesh.line(bottom, top, N_ALONG),
        2.0 * math.pi,
        N_AROUND,
        ORIGIN,
        AXIS,
        element_type="TRI3",
    )
    ends = pc.mesh.points_on_plane(tube, ORIGIN, AXIS) | pc.mesh.points_on_plane(
        tube, [0.0, LENGTH, 0.0], AXIS
    )
    ends = pc.mesh.consolidate(ends)

    fes = pc.FiniteElementSpace(tube)
    shell = pc.model.shell(fes, "kirchhoff", symmetry="orthotropic")
    model = shell
    for variable in ("u_x", "u_y", "u_z"):
        model = model | pc.model.dirichlet(ends, shell, variable)

    # The fibre: cos(30°) along the axis y, sin(30°) along the hoop direction
    # (z, 0, −x) / RADIUS.
    x = pc.node_field.positions(tube, ["X"])
    z = pc.node_field.positions(tube, ["Z"])
    hoop = math.sin(FIBRE_ANGLE) / RADIUS
    fibre = (hoop * z).rename_component("Z", "V1X") | (-hoop * x).rename_component(
        "X", "V1Z"
    )
    constants = pc.element_field.material_field(
        shell,
        [
            ("E_1", E_1),
            ("E_2", E_2),
            ("nu_12", NU_12),
            ("G_12", G_12),
            ("h", THICKNESS),
            ("rho", RHO),
            ("V1Y", math.cos(FIBRE_ANGLE)),
        ],
    )
    materials = pc.element_field.consolidate(constants | fibre.interp_to_gauss(fes))

    stiffness = pc.matrix.stiffness(model, materials)
    mass = pc.matrix.mass(shell, materials)
    modes = pc.solver.eigen(stiffness, mass, 2 * N_PAIRS)

    # The nodes of the circle at mid-height, by increasing angle.
    circle = pc.mesh.points_on_plane(tube, [0.0, LENGTH / 2.0, 0.0], AXIS)
    points = []
    for i in range(circle.cell_count):
        node = circle.node(0, i, 0)
        px, _, pz = node.position()
        points.append((math.degrees(math.atan2(-pz, px)) % 360.0, node, px, pz))
    points.sort(key=lambda point: point[0])

    values, curves = {}, []
    for pair in range(N_PAIRS):
        mode = modes[2 * pair]
        shape = mode["shape"]
        radial = [
            (shape.value(node, "u_x") * px + shape.value(node, "u_z") * pz) / RADIUS
            for _, node, px, pz in points
        ]
        # Two changes of sign per wave.
        changes = sum(a * b < 0.0 for a, b in zip(radial, radial[1:] + radial[:1]))
        values[f"waves_{pair + 1}"] = changes / 2
        values[f"f_{pair + 1}"] = math.sqrt(mode["eigenvalue"]) / (2.0 * math.pi)
        largest = max(abs(u) for u in radial)
        curves.append([(p[0], u / largest) for p, u in zip(points, radial)])

    if out:
        (pc.SubEvolution(curves[0]) | pc.SubEvolution(curves[2])).plot(
            x_label="angle around the tube (°)",
            y_label="radial displacement (largest = 1)",
            title="vibr14_3d — mid-height circle, pairs 1 (zone 0) and 3 (zone 1)",
            save=os.path.join(out, "modes.svg"),
        )
    return values


if __name__ == "__main__":
    print(main("."))
