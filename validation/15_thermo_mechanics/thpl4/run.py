"""thpl4 — thick hollow sphere heated from the inside, perfect plasticity, axisymmetric, QUA8.

Problem: a hollow sphere of inner radius 1 mm and outer radius 2 mm, free of
load, is heated: T(r) = 2·ΔT/r, where ΔT, the temperature difference between
the two faces, grows from 0 to 264.83 °C. The inner face yields at ΔT = 98 °C, the
plastic zone then grows outwards, and the outer face yields at ΔT = 264.83 °C.
Reference (Durban, 1983): displacements and stresses at the first yielding,
stresses and radius of the plastic zone at ΔT = 196 °C, that radius at
ΔT = 264.83 °C.

Mesh: the `.dgibi` file's quarter of the meridian section, 11 × 10 QUA8: 11 elements
through the wall (7 from 1 to 1.5 mm, 4 from 1.5 to 2 mm, of growing size), 10
over the 90°. The 18 steps of the `.dgibi` file's complete computation.

Running::

    python validation/15_thermo_mechanics/thpl4/run.py
"""

import itertools
import math
import os

import pyrucast as pc

E, NU, ALPHA, SIGMA_Y = 200e3, 0.3, 1e-5, 200.0  # MPa, —, /°C, MPa
T_REF = 0.0  # °C
R_IN, R_MID, R_OUT = 1.0, 1.5, 2.0  # mm
# Through the wall: the number of elements and the ratio of each size to the one before.
N_IN, GROWTH_IN = 7, (0.1 + math.sqrt(1.01)) ** 2
N_OUT, GROWTH_OUT = 4, (0.01 + math.sqrt(1.0001)) ** 2
N_ARC = 10
# ΔT (°C) at the times 0, 1, ..., 18.
DELTA_T = [0.0, 98.0, 110.0, 120.0, 130.0, 140.0, 150.0, 155.0, 160.0, 180.0]
DELTA_T += [188.0, 196.0, 210.0, 220.0, 230.0, 240.0, 250.0, 255.0, 264.83]
STEP_98, STEP_196, STEP_265 = 1, 11, 18


def main(out: str | None = None) -> dict[str, float]:
    coords = pc.Coords.axisymmetric()
    # The radial edge z = 0: one SEG3 after the other.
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
    sphere = pc.mesh.revolve(edge, math.pi / 2.0, N_ARC, [0.0, 0.0])

    fes = pc.FiniteElementSpace(sphere)
    plasticity = pc.model.plasticity_perfect(fes, "axisymmetric")
    axis = pc.mesh.points_on_line(sphere, [0.0, R_IN], [0.0, R_OUT])
    model = (
        plasticity
        | pc.model.dirichlet(pc.mesh.consolidate(edge.to_poi1()), plasticity, "u_y")
        | pc.model.dirichlet(axis, plasticity, "u_x")
    )
    materials = pc.element_field.material_field(
        model, [("E", E), ("nu", NU), ("alpha", ALPHA), ("sigma_y", SIGMA_Y)]
    )
    # The temperature for ΔT = 1, T = 2/r at the nodes, carried to the Gauss points.
    x = pc.node_field.positions(sphere, ["X"]).rename_component("X", "T")
    y = pc.node_field.positions(sphere, ["Y"]).rename_component("Y", "T")
    unit = pc.element_field.interp_to_gauss((x * x + y * y) ** -0.5 * 2.0, fes)
    data = {
        "model": model,
        "times": [float(i) for i in range(len(DELTA_T))],
        "materials": materials,
        "variables": pc.Evolution(
            [(float(i), unit * dt) for i, dt in enumerate(DELTA_T)], abscissa_type="t"
        ),
        "t_ref": T_REF,
    }
    pc.stepping.step_by_step(data)

    def nodal_stress(step):
        return pc.node_field.to_nodes(data["results"][step]["behaviour"])

    def yielded_limit(step):
        """The yielded Gauss point farthest from the centre, in the row of elements
        along z = 0: its radius and its hoop stress."""
        state = data["results"][step]["behaviour"][0]
        yielded = []
        for cell in range(N_IN + N_OUT):
            for g in range(state.gauss_count):
                if state.value(cell, g, "p") > 0.0:
                    r = math.hypot(
                        points.value(cell, g, "X"), points.value(cell, g, "Y")
                    )
                    yielded.append((r, state.value(cell, g, "sigma_zz")))
        return max(yielded)

    points = pc.element_field.interp_to_gauss(
        pc.node_field.positions(sphere, ["X", "Y"]), fes
    )[0]
    u_98 = data["results"][STEP_98]["displacement"]
    stress_98, stress_196 = nodal_stress(STEP_98), nodal_stress(STEP_196)
    r_196, stt_r_196 = yielded_limit(STEP_196)
    r_265, _ = yielded_limit(STEP_265)

    if out:
        sphere.plot(
            title="thpl4 — cumulated plastic strain p at ΔT = 264.83 °C",
            field=data["results"][STEP_265]["behaviour"],
            component="p",
            cmap="viridis",
            view=(0.0, 90.0, 1.0),  # facing the meridian plane
            save=os.path.join(out, "p.svg"),
        )
    return {
        "ur_A_98": u_98.value(a, "u_x") * 1e3,
        "ur_B_98": u_98.value(b, "u_x") * 1e3,
        "srr_M_98": stress_98.value(m, "sigma_xx"),
        "stt_A_98": stress_98.value(a, "sigma_zz"),
        "stt_B_98": stress_98.value(b, "sigma_zz"),
        "stt_A_196": stress_196.value(a, "sigma_zz"),
        "stt_B_196": stress_196.value(b, "sigma_zz"),
        "r_196": r_196,
        "stt_r_196": stt_r_196,
        "r_265": r_265,
    }


if __name__ == "__main__":
    print(main("."))
