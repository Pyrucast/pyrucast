"""formation_pasapas_4_solution — heat crosses a gap as long as it is closed, QUA4.

Problem: two bars in line, 1 m long, are separated by a gap of 0.01 m and held along x at
their outer ends. The outer end of the first one is brought to 500 °C at t = 0, that of the
second one stays at 20 °C, the temperature of both bars at the start. The first bar expands
and closes the gap. From then on a relation gives the two faces the same temperature, and
heat flows into the second bar; the first one cools down and shrinks, the gap opens again
and the relation is taken off: the contact comes and goes. The relation is put on or taken
off after each mechanical solve, and heat and mechanics are repeated in the step until they
agree.
Reference: everything depends on x alone. The temperature is a series of modes: those of
two separate bars while the gap is open, those of the two bars joined while it is closed.
The gap changes state when the free growth of the two bars crosses its width.

Compared: the instants when the gap closes and opens, the temperature of the faces and the
force between the bars; that the faces have the same temperature when the gap is closed, and
that the second bar receives nothing when it is open.

Mesh and times: the `.dgibi` file's — 10 × 1 QUA4 for each bar, 100 steps of 5000 s.

Running::

    python validation/15_thermo_mechanics/formation_pasapas_4_solution/run.py
"""

import os
from itertools import pairwise

import pyrucast as pc

LENGTH, HEIGHT = 1.0, 0.1  # m, of each bar
GAP = 0.01  # m
CLOSED = 1e-10  # m, the gap is closed below this width
N_X = 10  # cells along each bar
E, NU, ALPHA = 200e9, 0.3, 12e-6  # Pa, -, 1/°C
RHO = 7800.0  # kg/m³
K_1, CP_1 = 60.0, 800.0  # W/m/K, J/kg/K, first bar
K_2, CP_2 = 80.0, 100.0  # second bar
T_HOT, T_COLD = 500.0, 20.0  # °C; no expansion at T_COLD
STEP, N_STEPS = 5e3, 100  # s, -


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
    p2 = bar_1.nearest_node([LENGTH, 0.0])
    p3 = bar_2.nearest_node([LENGTH + GAP, 0.0])

    space_1, space_2 = pc.FiniteElementSpace(bar_1), pc.FiniteElementSpace(bar_2)
    heat_1 = pc.model.heat_conduction(space_1)
    heat_2 = pc.model.heat_conduction(space_2)
    solid_1 = pc.model.elasticity(space_1, "plane_strain")
    solid_2 = pc.model.elasticity(space_2, "plane_strain")
    hot = pc.model.dirichlet(hot_end, heat_1, "T")
    cold = pc.model.dirichlet(cold_end, heat_2, "T")
    # At each of the two heights: u_x(face 1) − u_x(face 2) ≤ GAP.
    contact = pc.model.mpc(
        [(face_1, "u_x", 1.0), (face_2, "u_x", -1.0)], solid_1 | solid_2, sense="<="
    )
    apart = (
        heat_1
        | heat_2
        | solid_1
        | solid_2
        | hot
        | cold
        | pc.model.dirichlet(bar_1, solid_1, "u_y")
        | pc.model.dirichlet(bar_2, solid_2, "u_y")
        | pc.model.dirichlet(hot_end, solid_1, "u_x")
        | pc.model.dirichlet(cold_end, solid_2, "u_x")
        | contact
    )
    # The same, and at each of the two heights: T(face 1) − T(face 2) = 0.
    joined = apart | pc.model.mpc(
        [(face_1, "T", 1.0), (face_2, "T", -1.0)], heat_1 | heat_2
    )

    def width(displacement: pc.NodeField) -> float:
        """The width of the gap (m)."""
        return GAP + displacement.value(p3, "u_x") - displacement.value(p2, "u_x")

    def join_if_closed(_data, _state, mechanics):
        closed = width(mechanics.solution) < CLOSED
        return {"model": joined if closed else apart}

    common = [("rho", RHO), ("E", E), ("nu", NU), ("alpha", ALPHA)]
    data = {
        "model": apart,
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
        "coherence": True,
        "hooks": {"after_mechanics": join_if_closed},
    }
    pc.stepping.step_by_step(data)
    records = data["results"]

    def t_1(record):
        return record["temperature"].value(p2, "T")

    def t_2(record):
        return record["temperature"].value(p3, "T")

    def is_closed(record):
        return width(record["displacement"]) < CLOSED

    def heat_in_2(record):
        """The heat held by the second bar, per metre of thickness (J/m)."""
        return RHO * CP_2 * pc.measure.integral(record["temperature"], "T", space_2)

    def flux_received(start, end):
        """What crossed the gap in a step, from the heat the second bar stores and
        gives out at its cold end (W/m²)."""
        stored = (heat_in_2(end) - heat_in_2(start)) / STEP
        given_out = -end["reactions"].restrict(cold_end).sum("q")
        return (stored + given_out) / HEIGHT

    # The ends of the steps where the gap closes or opens, in order.
    changes = [
        end["time"]
        for start, end in pairwise(records)
        if is_closed(start) != is_closed(end)
    ]
    closed, opened, closed_again = changes[:3]
    at = {record["time"]: record for record in records}

    if out:
        # Up to 300000 s: the same cycle comes back afterwards.
        shown = [record for record in records if record["time"] <= 300e3]

        def plot(name, title, quantities):
            """One curve per quantity, against the time."""
            drawn = pc.Evolution.empty()
            for quantity in quantities:
                points = [(1e-3 * r["time"], quantity(r)) for r in shown]
                drawn = drawn | pc.SubEvolution(points)
            drawn.plot(
                x_label="t (1000 s)", title=title, save=os.path.join(out, f"{name}.svg")
            )

        plot(
            "gap",
            "formation_pasapas_4_solution — width of the gap (mm)",
            [lambda record: 1e3 * width(record["displacement"])],
        )
        plot(
            "T",
            "T (°C) at the gap: first bar (zone 0), second bar (zone 1)",
            [t_1, t_2],
        )
    return {
        "t_closed": closed,
        "t_opened": opened,
        "period": closed_again - closed,
        "T_1_150": t_1(at[150e3]),
        "T_1_250": t_1(at[250e3]),
        # The force the first bar exerts on the second one, per metre of thickness.
        "force_150": 1e-6 * at[150e3]["reactions"].restrict(face_2).sum("f_x"),
        "T_1_end": t_1(records[-1]),
        "T_jump": max(abs(t_1(r) - t_2(r)) for r in records if is_closed(r)),
        "flux_open": max(
            abs(flux_received(start, end))
            for start, end in pairwise(records)
            if not is_closed(end)
        ),
    }


if __name__ == "__main__":
    print(main("."))
