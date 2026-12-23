"""thpl3 — hollow cylinder heated on its outer face, perfect plasticity, axisymmetric, QUA8.

Problem: a hollow cylinder of inner radius 1 mm and outer radius 2 mm, free of
load and held between two fixed planes along its axis (u_z = 0), is heated:
T(r) = T_out·ln(r)/ln(2), where the temperature T_out of the outer face grows from
0 to 200 °C; the inner face stays at 0 °C. Both faces yield.
Reference (mean of two computations, by Framasoft and by the CETIM, test SSNA04/90
of the Commission V.P.C.S.): displacements and stresses at T_out = 200 °C.

Mesh: the `.dgibi` file's slice 0.1 mm high, 10 QUA8 through the wall (7 from 1 to
1.497 mm, 3 from 1.497 to 2 mm, of growing size). The 10 steps of the `.dgibi` file.

Running::

    python validation/15_thermo_mechanics/thpl3/run.py
"""

import itertools
import math
import os

import pyrucast as pc

E, NU, ALPHA, SIGMA_Y = 200e3, 0.3, 12e-6, 300.0  # MPa, —, /°C, MPa
T_REF = 0.0  # °C
R_IN, R_MID, R_OUT, HEIGHT = 1.0, 1.497, 2.0, 0.1  # mm
# Through the wall: the number of elements and the ratio of each size to the one before.
N_IN, GROWTH_IN = 7, 1.2224650756377167
N_OUT, GROWTH_OUT = 3, 1.2195490993481357
# T_out (°C) at the times 0, 1, ..., 10, as Cast3M reads them from the `.dgibi` file.
T_OUT = [0.0, 20.0, 40.0, 60.0, 80.0, 100.0, 120.0, 130.0, 140.0, 180.0, 200.0]


def main(out: str | None = None) -> dict[str, float]:
    coords = pc.Coords.axisymmetric()
    # The edge z = 0, through the wall: one SEG3 after the other.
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
    wall = pc.mesh.extrude(pc.mesh.consolidate(edge), [0.0, HEIGHT], 1)

    fes = pc.FiniteElementSpace(wall)
    plasticity = pc.model.plasticity_perfect(fes, "axisymmetric")
    bottom = pc.mesh.points_on_plane(wall, [0.0, 0.0], [0.0, 1.0])
    top = pc.mesh.points_on_plane(wall, [0.0, HEIGHT], [0.0, 1.0])
    model = (
        plasticity
        | pc.model.dirichlet(bottom, plasticity, "u_y")
        | pc.model.dirichlet(top, plasticity, "u_y")
    )
    materials = pc.element_field.material_field(
        model, [("E", E), ("nu", NU), ("alpha", ALPHA), ("sigma_y", SIGMA_Y)]
    )
    # The temperature for T_out = 1, ln(r)/ln(2) at the nodes, carried to the Gauss points.
    radius = pc.node_field.positions(wall, ["X"]).rename_component("X", "T")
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
    stress = pc.node_field.to_nodes(data["results"][-1]["behaviour"])

    if out:
        curves = pc.Evolution.empty()
        for component in ("sigma_xx", "sigma_zz", "sigma_yy"):
            points = [(n.position()[0], stress.value(n, component)) for n in nodes]
            curves = curves | pc.SubEvolution(points)
        curves.plot(
            x_label="r (mm)",
            y_label="stress (MPa)",
            title="thpl3 — σ_rr (zone 0), σ_θθ (zone 1), σ_zz (zone 2) at 200 °C",
            save=os.path.join(out, "stresses.svg"),
        )
    return {
        "ur_A": u.value(a, "u_x") * 1e3,
        "ur_B": u.value(b, "u_x") * 1e3,
        "stt_A": stress.value(a, "sigma_zz"),
        "stt_B": stress.value(b, "sigma_zz"),
        "stt_M": stress.value(m, "sigma_zz"),
        "szz_A": stress.value(a, "sigma_yy"),
        "szz_B": stress.value(b, "sigma_yy"),
        "szz_M": stress.value(m, "sigma_yy"),
        "srr_M": stress.value(m, "sigma_xx"),
    }


if __name__ == "__main__":
    print(main("."))
