"""formation_pasapas_4_solution_bis — heat crosses a gap, the better the harder it is closed, QUA4.

Problem: two bars in line, 1 m long, are separated by a gap of 0.01 m and held along x at
their outer ends. The outer end of the first one is brought to 500 °C at t = 0, that of the
second one stays at 20 °C, the temperature of both bars at the start. Heat crosses the gap
through an exchange whose coefficient grows with the force between the bars, from 10 W/m²/K
when they do not touch. The first bar expands and closes the gap; the heat then flows, the
first bar cools down and shrinks, and the gap opens again: the contact comes and goes. The
exchange reads the force of the step before, as Cast3M does with this file; a second
computation repeats heat and mechanics until it reads the force of the step itself.
Reference: everything depends on x alone. While the gap is open the first time, the
temperature is a series of the modes of two bars linked by a constant exchange. Afterwards, a
separate one-dimensional solution, with the force of two bars in series.

Compared: the temperature of the two faces and the width of the gap before the first contact,
the instants when the gap closes and opens, the force; the coefficient found from the heat
the second bar receives, against that of the force.

Mesh and times: the `.dgibi` file's — 10 × 1 QUA4 for each bar, 100 steps of 5000 s.

Running::

    python validation/15_thermo_mechanics/formation_pasapas_4_solution_bis/run.py
"""

import os
from itertools import pairwise

import pyrucast as pc

LENGTH, HEIGHT = 1.0, 0.1  # m, of each bar
GAP = 0.01  # m
N_X = 10  # cells along each bar
E, NU, ALPHA = 200e9, 0.3, 12e-6  # Pa, -, 1/°C
RHO = 7800.0  # kg/m³
K_1, CP_1 = 60.0, 800.0  # W/m/K, J/kg/K, first bar
K_2, CP_2 = 80.0, 100.0  # second bar
T_HOT, T_COLD = 500.0, 20.0  # °C; no expansion at T_COLD
# (N per metre of thickness, W/m²/K); the last value holds beyond the last force.
H_OF_FORCE = [(0.0, 10.0), (1e7, 5000.0)]
STEP, N_STEPS = 5e3, 100  # s, -
PASSES = 30  # at most, of heat and mechanics in a step


def main(out: str | None = None) -> dict[str, float]:
    coords = pc.Coords(2)

    def bar_from(x: float) -> pc.Mesh:
        """A bar whose left end is at ``x``."""
        left_end = pc.mesh.line(
            coords.add_node([x, 0.0]), coords.add_node([x, HEIGHT]), 1
        )
        return pc.mesh.extrude(left_end, [LENGTH, 0.0], N_X)

    def end_side(bar: pc.Mesh, x: float) -> pc.Mesh:
        """The side of ``bar`` at ``x``, from bottom to top."""
        return pc.mesh.line(
            bar.nearest_node([x, 0.0]), bar.nearest_node([x, HEIGHT]), 1
        )

    bar_1, bar_2 = bar_from(0.0), bar_from(LENGTH + GAP)
    side_1, side_2 = end_side(bar_1, LENGTH), end_side(bar_2, LENGTH + GAP)
    face_1, face_2 = pc.mesh.to_poi1(side_1), pc.mesh.to_poi1(side_2)
    hot_end = pc.mesh.to_poi1(end_side(bar_1, 0.0))
    cold_end = pc.mesh.to_poi1(end_side(bar_2, 2.0 * LENGTH + GAP))

    space_1, space_2 = pc.FiniteElementSpace(bar_1), pc.FiniteElementSpace(bar_2)
    heat_1 = pc.model.heat_conduction(space_1)
    heat_2 = pc.model.heat_conduction(space_2)
    solid_1 = pc.model.elasticity(space_1, "plane_strain")
    solid_2 = pc.model.elasticity(space_2, "plane_strain")
    # The two faces are GAP apart: `tol` accepts them as facing each other.
    exchange = pc.model.interface_transfer(
        pc.FiniteElementSpace(side_1),
        pc.FiniteElementSpace(side_2),
        heat_1 | heat_2,
        ["T"],
        tol=1.1 * GAP,
    )
    hot = pc.model.dirichlet(hot_end, heat_1, "T")
    cold = pc.model.dirichlet(cold_end, heat_2, "T")
    # At each of the two heights: u_x(face 1) − u_x(face 2) ≤ GAP.
    contact = pc.model.mpc(
        [(face_1, "u_x", 1.0), (face_2, "u_x", -1.0)], solid_1 | solid_2, sense="<="
    )
    model = (
        heat_1
        | heat_2
        | exchange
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
    common = [("rho", RHO), ("E", E), ("nu", NU), ("alpha", ALPHA)]
    bars = pc.element_field.material_field(
        heat_1 | solid_1, [("k", K_1), ("cp", CP_1), *common]
    ) | pc.element_field.material_field(
        heat_2 | solid_2, [("k", K_2), ("cp", CP_2), *common]
    )
    h_curve = pc.Evolution(H_OF_FORCE, out_of_range="clamp")

    def h_of(force: float) -> float:
        """The exchange coefficient under the contact force ``force``."""
        (h,) = h_curve.interpolate_scalars(force)
        return h

    def materials_under(force: float) -> pc.ElementField:
        return bars | pc.element_field.material_field(exchange, [("h_T", h_of(force))])

    def computation(coherence: bool) -> list[dict]:
        """The records of the steps, the state at t = 0 first."""
        last = {"force": 0.0}  # the contact force the mechanics last gave

        def note_force(_data, _state, mechanics):
            # Cᵀλ is the opposite of the reactions.
            last["force"] = -mechanics.constraint_forces.restrict(face_2).sum("f_x")

        def exchange_under_force(_data, _state):
            return materials_under(last["force"])

        data = {
            "model": model,
            "times": [STEP * i for i in range(N_STEPS + 1)],
            "materials": materials_under(0.0),
            "loads": (pc.NodeField(hot.multiplier_mesh(), ["imposed"]) + T_HOT)
            | (pc.NodeField(cold.multiplier_mesh(), ["imposed"]) + T_COLD)
            | (pc.NodeField(contact.multiplier_mesh(), ["imposed"]) + GAP),
            "initial": {"temperature": pc.NodeField(bar_1 | bar_2, ["T"]) + T_COLD},
            "t_ref": T_COLD,
            "coherence": coherence,
            "coherence_passes": PASSES,
            "hooks": {
                "after_mechanics": note_force,
                "heat_material_update": exchange_under_force,
            },
        }
        pc.stepping.step_by_step(data)
        return data["results"]

    # One pass per step: the heat reads the force of the step before.
    before = computation(coherence=False)
    # Passes until the temperature no longer changes: the force of the step itself.
    now = computation(coherence=True)

    p2 = bar_1.nearest_node([LENGTH, 0.0])
    p3 = bar_2.nearest_node([LENGTH + GAP, 0.0])

    def t_1(record):
        return record["temperature"].value(p2, "T")

    def t_2(record):
        return record["temperature"].value(p3, "T")

    def gap(record):
        """The width of the gap (mm)."""
        u = record["displacement"]
        return 1e3 * (GAP + u.value(p3, "u_x") - u.value(p2, "u_x"))

    def force(record):
        """The force the first bar exerts on the second one, per metre of thickness (N/m)."""
        if record["reactions"] is None:  # at t = 0, before any step
            return 0.0
        return record["reactions"].restrict(face_2).sum("f_x")

    def heat_in_2(record):
        """The heat held by the second bar, per metre of thickness (J/m)."""
        return RHO * CP_2 * pc.measure.integral(record["temperature"], "T", space_2)

    def h_received(start, end):
        """The coefficient of a step, from the heat the second bar stores and gives out."""
        stored = (heat_in_2(end) - heat_in_2(start)) / STEP
        given_out = -end["reactions"].restrict(cold_end).sum("q")
        flux = (stored + given_out) / HEIGHT
        return flux / (t_1(end) - t_2(end))

    def changes(records):
        """The ends of the steps where the gap closes or opens, in order (s)."""
        touching = [force(record) > 0.0 for record in records[1:]]
        times = [record["time"] for record in records[1:]]
        return [
            times[i] for i in range(1, len(times)) if touching[i] != touching[i - 1]
        ]

    at = {record["time"]: record for record in before}
    closed, opened, closed_again = changes(before)[:3]
    closed_now, opened_now, closed_again_now = changes(now)[:3]

    if out:

        def plot(name, title, curves):
            """One curve per (records, quantity) pair, against the time."""
            drawn = pc.Evolution.empty()
            for records, quantity in curves:
                points = [(1e-3 * r["time"], quantity(r)) for r in records]
                drawn = drawn | pc.SubEvolution(points)
            drawn.plot(
                x_label="t (1000 s)", title=title, save=os.path.join(out, f"{name}.svg")
            )

        plot(
            "gap",
            "Width of the gap (mm), the exchange reading the force of the step before "
            "(zone 0), of the step (zone 1)",
            [(before, gap), (now, gap)],
        )
        plot(
            "T",
            "T (°C) at the gap, force of the step before: first bar (zone 0), "
            "second bar (zone 1)",
            [(before, t_1), (before, t_2)],
        )
    return {
        "T_1_100": t_1(at[100e3]),
        "T_2_100": t_2(at[100e3]),
        "gap_50": gap(at[50e3]),
        "t_closed": closed,
        "t_opened": opened,
        "period": closed_again - closed,
        "force_125": 1e-6 * force(at[125e3]),
        "T_1_end": t_1(before[-1]),
        "T_2_end": t_2(before[-1]),
        "h_before": max(
            abs(h_received(start, end) / h_of(force(start)) - 1.0)
            for start, end in pairwise(before)
        ),
        "t_opened_now": opened_now,
        "period_now": closed_again_now - closed_now,
        "h_now": max(
            abs(h_received(start, end) / h_of(force(end)) - 1.0)
            for start, end in pairwise(now)
        ),
    }


if __name__ == "__main__":
    print(main("."))
