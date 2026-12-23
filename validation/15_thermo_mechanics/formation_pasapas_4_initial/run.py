"""formation_pasapas_4_initial — a heated bar expands until it touches another one, QUA4.

Problem: two bars in line, 1 m long, are separated by a gap of 0.01 m and held along x at
their outer ends. The outer end of the first one is brought to 500 °C at t = 0, that of the
second one stays at 20 °C, the temperature of both bars at the start. No heat crosses the
gap: the first bar heats up to 500 °C, expands, and closes the gap; it then presses on the
second one. A one-sided relation between the two faces keeps the gap from becoming negative.
Reference: with u_y = 0 everywhere, in plane strain, the problem depends on x alone. The
temperature is the Fourier series of a bar held at one end and insulated at the other. While
the gap is open, the first bar grows by (1 + ν)/(1 − ν)·α·(mean of T − 20 °C) × 1 m; then the
force is that of two bars in series, which share the growth in excess of the gap.

Compared: T at the face of the first bar on the gap, the width of the gap, the instant when
it closes, the force between the two bars.

Mesh and times: the `.dgibi` file's — 10 × 1 QUA4 for each bar, 100 steps of 5000 s.

Running::

    python validation/15_thermo_mechanics/formation_pasapas_4_initial/run.py
"""

import math
import os

import pyrucast as pc

LENGTH, HEIGHT = 1.0, 0.1  # m, of each bar
GAP = 0.01  # m
N_X = 10  # cells along each bar
E, NU, ALPHA = 200e9, 0.3, 12e-6  # Pa, -, 1/°C
RHO = 7800.0  # kg/m³
K_1, CP_1 = 60.0, 800.0  # W/m/K, J/kg/K, first bar
K_2, CP_2 = 80.0, 100.0  # second bar
T_HOT, T_COLD = 500.0, 20.0  # °C; no expansion at T_COLD
STEP, N_STEPS = 5e3, 100  # s, -


def growth(t: float) -> float:
    """What the first bar would grow by at the time ``t`` with nothing in front of it (m)."""
    decay = K_1 / (RHO * CP_1) * (math.pi / (2.0 * LENGTH)) ** 2 * t
    odd = range(1, 200, 2)
    missing = sum(8.0 / (math.pi * n) ** 2 * math.exp(-(n**2) * decay) for n in odd)
    mean = (T_HOT - T_COLD) * (1.0 - missing)
    return (1.0 + NU) / (1.0 - NU) * ALPHA * mean * LENGTH


def main(out: str | None = None) -> dict[str, float]:
    coords = pc.Coords(2)

    def bar_from(x: float) -> pc.Mesh:
        """A bar whose left end is at ``x``."""
        left_end = pc.mesh.line(
            coords.add_node([x, 0.0]), coords.add_node([x, HEIGHT]), 1
        )
        return pc.mesh.extrude(left_end, [LENGTH, 0.0], N_X)

    def end_nodes(bar: pc.Mesh, x: float) -> pc.Mesh:
        """The two nodes of ``bar`` at ``x``, the lower one first."""
        return pc.mesh.poi1_from_nodes(
            [bar.nearest_node([x, 0.0]), bar.nearest_node([x, HEIGHT])]
        )

    bar_1, bar_2 = bar_from(0.0), bar_from(LENGTH + GAP)
    hot_end, face_1 = end_nodes(bar_1, 0.0), end_nodes(bar_1, LENGTH)
    face_2 = end_nodes(bar_2, LENGTH + GAP)
    cold_end = end_nodes(bar_2, 2.0 * LENGTH + GAP)

    space_1, space_2 = pc.FiniteElementSpace(bar_1), pc.FiniteElementSpace(bar_2)
    heat_1 = pc.model.heat_conduction(space_1)
    heat_2 = pc.model.heat_conduction(space_2)
    solid_1 = pc.model.elasticity(space_1, "plane_strain")
    solid_2 = pc.model.elasticity(space_2, "plane_strain")
    solids = solid_1 | solid_2
    hot = pc.model.dirichlet(hot_end, heat_1, "T")
    cold = pc.model.dirichlet(cold_end, heat_2, "T")
    # At each of the two heights: u_x(face 1) − u_x(face 2) ≤ GAP.
    contact = pc.model.mpc(
        [(face_1, "u_x", 1.0), (face_2, "u_x", -1.0)], solids, sense="<="
    )
    model = (
        heat_1
        | heat_2
        | solids
        | hot
        | cold
        | pc.model.dirichlet(bar_1, solid_1, "u_y")
        | pc.model.dirichlet(bar_2, solid_2, "u_y")
        | pc.model.dirichlet(hot_end, solid_1, "u_x")
        | pc.model.dirichlet(cold_end, solid_2, "u_x")
        | contact
    )
    common = [("rho", RHO), ("E", E), ("nu", NU), ("alpha", ALPHA)]
    data = {
        "model": model,
        "times": [STEP * i for i in range(N_STEPS + 1)],
        "materials": pc.element_field.material_field(
            heat_1 | solid_1, [("k", K_1), ("cp", CP_1), *common]
        )
        | pc.element_field.material_field(
            heat_2 | solid_2, [("k", K_2), ("cp", CP_2), *common]
        ),
        "loads": (pc.NodeField(hot.multiplier_mesh(), ["imposed"]) + T_HOT)
        | (pc.NodeField(cold.multiplier_mesh(), ["imposed"]) + T_COLD)
        | (pc.NodeField(contact.multiplier_mesh(), ["imposed"]) + GAP),
        "initial": {"temperature": pc.NodeField(bar_1 | bar_2, ["T"]) + T_COLD},
        "t_ref": T_COLD,
    }
    pc.stepping.step_by_step(data)

    p2 = bar_1.nearest_node([LENGTH, 0.0])
    p3 = bar_2.nearest_node([LENGTH + GAP, 0.0])
    # From the first step on: the results begin with the state at t = 0.
    times, temperatures, gaps, forces = [], [], [], []
    for record in data["results"][1:]:
        u = record["displacement"]
        times.append(record["time"])
        temperatures.append(record["temperature"].value(p2, "T"))
        gaps.append(1e3 * (GAP + u.value(p3, "u_x") - u.value(p2, "u_x")))
        # The force the first bar exerts on the second one, per metre of thickness.
        forces.append(1e-6 * record["reactions"].restrict(face_2).sum("f_x"))

    if out:
        # Up to 150000 s: the gap stays closed afterwards.
        shown = range(times.index(150e3) + 1)
        computed = pc.SubEvolution([(1e-3 * times[i], gaps[i]) for i in shown])
        exact = pc.SubEvolution(
            [(1e-3 * times[i], 1e3 * max(GAP - growth(times[i]), 0.0)) for i in shown]
        )
        (computed | exact).plot(
            x_label="t (1000 s)",
            title="formation_pasapas_4_initial — width of the gap (mm): "
            "computed (zone 0), exact (zone 1)",
            save=os.path.join(out, "gap.svg"),
        )
    at = times.index
    return {
        "T_50": temperatures[at(50e3)],
        "T_100": temperatures[at(100e3)],
        "gap_25": gaps[at(25e3)],
        "gap_50": gaps[at(50e3)],
        "t_closed": next(t for t, force in zip(times, forces) if force > 0.0),
        "force_150": forces[at(150e3)],
        "force_end": forces[-1],
        "gap_end": gaps[-1],
    }


if __name__ == "__main__":
    print(main("."))
