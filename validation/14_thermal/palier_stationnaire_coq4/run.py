"""palier_stationnaire_coq4 — pressure in the oil film of a journal bearing, QUA4.

Problem: a shaft turns in a bearing of length L = its diameter D, filled with oil. Its
centre is moved by e from the centre of the bearing, so that the film has the thickness
h(θ) = C − e·cos θ, C being the clearance. The pressure p follows Reynolds' equation on
the unrolled film, x = R·θ around the shaft and y along it:

    div(h³ grad p) = 6 µ Ω ∂h/∂θ = 6 µ Ω e sin θ

This is a steady heat conduction, p being the temperature, h³ the conductivity and
−6 µ Ω e sin θ the heat source. p = 0 at the end of the bearing, p(0) = p(2πR), and the
middle of the bearing is a plane of symmetry: half of the length is meshed.

The equation gives negative pressures, which the oil does not hold. The force F of the
film is the integral of the positive ones only (Gumbel's hypothesis).

Compared: |F|/F* = 1/S, S being the Sommerfeld number and F* = µ Ω L R (R/C)² / π, and
the angle of F, with the table published by Frene; two ways of giving the source, by its
values at the nodes or at the Gauss points.

Mesh: the `.dgibi` file's — 100 QUA4 around the shaft, 40 along half of the bearing.

Running::

    python validation/14_thermal/palier_stationnaire_coq4/run.py
"""

import math
import os

import pyrucast as pc

LENGTH, RADIUS = 10e-3, 5e-3  # m
CLEARANCE = 0.5e-3  # m
PERIMETER = 2.0 * math.pi * RADIUS
VISCOSITY = 1000.0 * 150e-6  # Pa·s
OMEGA = 100.0 * 2.0 * math.pi  # rad/s
FORCE_UNIT = VISCOSITY * OMEGA * LENGTH * RADIUS * (RADIUS / CLEARANCE) ** 2 / math.pi
N_THETA, N_LENGTH = 100, 40  # cells
RATIOS = [0.01, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99]  # e/C
# (e/C, angle in degrees) for L = D
FRENE_ANGLES = [
    (0.1, -79.5),
    (0.2, -74.0),
    (0.3, -68.0),
    (0.4, -62.5),
    (0.5, -56.5),
    (0.6, -50.5),
    (0.7, -44.0),
    (0.8, -36.0),
    (0.9, -26.0),
    (0.95, -19.0),
]


def main(out: str | None = None) -> dict[str, float]:
    coords = pc.Coords(2)
    start = coords.add_node([0.0, 0.0])
    end = coords.add_node([PERIMETER, 0.0])
    middle = pc.mesh.line(start, end, N_THETA)
    film = pc.mesh.extrude(middle, [0.0, LENGTH / 2], N_LENGTH)
    edge = pc.mesh.points_on_plane(film, [0.0, LENGTH / 2], [0.0, 1.0])
    # The two sides θ = 0 and θ = 2π, without their last node: p is held there.
    heights = [LENGTH / 2 * j / N_LENGTH for j in range(N_LENGTH)]
    side_0, side_2pi = (
        pc.mesh.poi1_from_nodes([film.nearest_node([x, y]) for y in heights])
        for x in (0.0, PERIMETER)
    )

    fes = pc.FiniteElementSpace(film)
    conduction = pc.model.heat_conduction(fes)
    held = pc.model.dirichlet(edge, conduction, "T")
    periodic = pc.model.mpc([(side_0, "T", 1.0), (side_2pi, "T", -1.0)], conduction)
    model = conduction | held | periodic
    source = pc.model.flux(fes, conduction, "q")

    # Fields are multiplied component by component: θ and what is computed from it
    # keep the name "X" of the coordinate until the end.
    theta = pc.node_field.positions(film, ["X"]) * (1.0 / RADIUS)
    theta_gauss = theta.interp_to_gauss(fes)
    cosine, sine = pc.field.cos(theta_gauss), pc.field.sin(theta_gauss)

    pressures, loads, angles, source_gaps = {}, {}, {}, []
    for ratio in RATIOS:
        e = ratio * CLEARANCE
        conductivity = (cosine * -e + CLEARANCE) ** 3
        amplitude = -6.0 * VISCOSITY * OMEGA * e

        # The source, by its values at the nodes, then at the Gauss points.
        from_nodes = (pc.field.sin(theta) * amplitude).interp_to_gauss(fes)
        from_gauss = sine * amplitude
        heat_1, heat_2 = (
            pc.node_field.external_forces(source, q.rename_component("X", "phi_q"))
            for q in (from_nodes, from_gauss)
        )
        gap = (heat_1 - heat_2).norm()
        source_gaps.append(gap / ((N_THETA + 1) * (N_LENGTH + 1)))

        stiffness = pc.matrix.stiffness(model, conductivity.rename_component("X", "k"))
        pressures[ratio] = pc.solver.solve(stiffness, heat_2)

        # The force: the positive pressures, on the two halves of the bearing.
        p = pressures[ratio]["T"].interp_to_gauss(fes).rename_component("T", "X")
        positive = p * p.mask(ge=0.0)
        force_x = 2.0 * pc.measure.integral(positive * cosine, "X")
        force_y = 2.0 * pc.measure.integral(positive * sine, "X")
        loads[ratio] = math.hypot(force_x, force_y) / FORCE_UNIT
        angles[ratio] = math.degrees(math.atan2(force_y, force_x))

    if out:
        nodes = [
            film.nearest_node([PERIMETER * i / N_THETA, 0.0])
            for i in range(N_THETA + 1)
        ]
        pc.SubEvolution(
            [
                (360.0 * i / N_THETA, pressures[0.5].value(node, "T") * 1e-3)
                for i, node in enumerate(nodes)
            ]
        ).plot(
            x_label="θ (°)",
            y_label="p (kPa)",
            title="palier_stationnaire_coq4 — p at the middle of the bearing, e/C = 0.5",
            save=os.path.join(out, "pressure.svg"),
        )
        (pc.SubEvolution(list(angles.items())) | pc.SubEvolution(FRENE_ANGLES)).plot(
            x_label="e/C",
            y_label="angle of the force (°)",
            title="palier_stationnaire_coq4 — computed (zone 0), Frene (zone 1)",
            save=os.path.join(out, "angle.svg"),
        )
    # Of the last eccentricity: both sources are proportional to e, so is their gap.
    source_gap_rel = gap / heat_2.norm()
    return {
        "load_05": loads[0.5],
        "source_gap": max(source_gaps),
        "source_gap_rel": source_gap_rel,
        "load_01": loads[0.1],
        "load_09": loads[0.9],
        "angle_01": angles[0.1],
        "angle_05": angles[0.5],
        "angle_09": angles[0.9],
    }


if __name__ == "__main__":
    print(main("."))
