"""thpl5 — hollow cylinder heated on its outer face, perfect plasticity, plane strain, QUA8.

Problem: a hollow cylinder of inner radius 1 mm and outer radius 2 mm, free of
load and unable to stretch along its axis (plane strain), is heated:
T(r) = T_out·ln(r)/ln(2), where the temperature T_out of the outer face grows from
0 to 200 °C; the inner face stays at 0 °C. Both faces yield.
Reference (mean of two computations, by Framasoft and by the CETIM, test SSNP05
of the Commission V.P.C.S.): displacements and stresses at T_out = 200 °C.

Mesh: the `.dgibi` file's quarter of the cross-section, 10 × 20 QUA8: 10 elements
through the wall (7 from 1 to 1.497 mm, 3 from 1.497 to 2 mm, of growing size), 20
over the 90°. The 10 steps of the `.dgibi` file's complete computation.

Running::

    python validation/15_thermo_mechanics/thpl5/run.py
"""

import itertools
import math
import os

import pyrucast as pc

E, NU, ALPHA, SIGMA_Y = 200e3, 0.3, 12e-6, 300.0  # MPa, —, /°C, MPa
T_REF = 0.0  # °C
R_IN, R_MID, R_OUT = 1.0, 1.497, 2.0  # mm
# Through the wall: the number of elements and the ratio of each size to the one before.
N_IN, GROWTH_IN = 7, 1.2224650756377167
N_OUT, GROWTH_OUT = 3, 1.2195490993481357
N_ARC = 20
# T_out (°C) at the times 0, 1, ..., 10, as Cast3M reads them from the `.dgibi` file.
T_OUT = [0.0, 120.0, 130.0, 140.0, 150.0, 160.0, 170.0, 175.0, 180.0, 195.0, 200.0]


def main(out: str | None = None) -> dict[str, float]:
    coords = pc.Coords(2)
    # The radial edge y = 0: one SEG3 after the other.
    nodes = [coords.add_node([R_IN, 0.0])]
    for start, end, n, growth in (
        (R_IN, R_MID, N_IN, GROWTH_IN),
        (R_MID, R_OUT, N_OUT, GROWTH_OUT),
    ):
        for i in range(1, n + 1):
            r = start + (end - start) * (growth**i - 1.0) / (growth**n - 1.0)
            nodes.append(coords.add_node([r, 0.0]))
    a, m, b = nodes[0], nodes[N_IN], nodes[-1]
    edge = pc.Mesh(coords, "SEG3")
    for left, right in itertools.pairwise(nodes):
        edge = edge | pc.mesh.line(left, right, 1, "SEG3")
    edge = pc.mesh.consolidate(edge)
    quarter = pc.mesh.revolve(edge, math.pi / 2.0, N_ARC, [0.0, 0.0])

    fes = pc.FiniteElementSpace(quarter)
    plasticity = pc.model.plasticity_perfect(fes, "plane_strain")
    # Symmetry about the two radial edges, y = 0 and x = 0.
    other_edge = pc.mesh.points_on_line(quarter, [0.0, R_IN], [0.0, R_OUT])
    model = (
        plasticity
        | pc.model.dirichlet(pc.mesh.consolidate(edge.to_poi1()), plasticity, "u_y")
        | pc.model.dirichlet(other_edge, plasticity, "u_x")
    )
    materials = pc.element_field.material_field(
        model, [("E", E), ("nu", NU), ("alpha", ALPHA), ("sigma_y", SIGMA_Y)]
    )
    # The temperature for T_out = 1, ln(r)/ln(2) at the nodes, carried to the Gauss points.
    x = pc.node_field.positions(quarter, ["X"]).rename_component("X", "T")
    y = pc.node_field.positions(quarter, ["Y"]).rename_component("Y", "T")
    radius = (x * x + y * y) ** 0.5
    unit = pc.element_field.interp_to_gauss(radius.log() * (1.0 / math.log(2.0)), fes)
    data = {
        "model": model,
        "times": [float(i) for i in range(len(T_OUT))],
        "materials": materials,
        "variables": pc.Evolution(
            [(float(i), unit * t) for i, t in enumerate(T_OUT)], abscissa_type="t"
        ),
        "t_ref": T_REF,
    }
    pc.stepping.step_by_step(data)
    u = data["results"][-1]["displacement"]
    # On the edge y = 0, x is the radial direction and y the hoop direction.
    stress = pc.node_field.to_nodes(data["results"][-1]["behaviour"])

    if out:
        curves = pc.Evolution.empty()
        for component in ("sigma_xx", "sigma_yy", "sigma_zz"):
            points = [(n.position()[0], stress.value(n, component)) for n in nodes]
            curves = curves | pc.SubEvolution(points)
        curves.plot(
            x_label="r (mm)",
            y_label="stress (MPa)",
            title="thpl5 — σ_rr (zone 0), σ_θθ (zone 1), σ_zz (zone 2) at 200 °C",
            save=os.path.join(out, "stresses.svg"),
        )
    return {
        "ur_A": u.value(a, "u_x") * 1e3,
        "ur_B": u.value(b, "u_x") * 1e3,
        "stt_A": stress.value(a, "sigma_yy"),
        "stt_B": stress.value(b, "sigma_yy"),
        "stt_M": stress.value(m, "sigma_yy"),
        "szz_A": stress.value(a, "sigma_zz"),
        "szz_B": stress.value(b, "sigma_zz"),
        "szz_M": stress.value(m, "sigma_zz"),
        "srr_M": stress.value(m, "sigma_xx"),
    }


if __name__ == "__main__":
    print(main("."))
