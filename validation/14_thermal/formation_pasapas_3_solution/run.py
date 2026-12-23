"""formation_pasapas_3_solution — a heated chip on a plate, its source following T, HEX8.

Problem: a chip of 20 × 20 × 2 mm lies at the centre of a plate of 50 × 50 × 2 mm.
Both start at 25 °C and exchange heat with air at 25 °C through their lower and upper
faces. The chip produces heat. The temperature is computed twice: up to t = 600 s with
a constant source of 1 W, then up to t = 200 s with a source that grows with the
temperature (Arrhenius law, 1 W at 25 °C).

Compared: the temperature on a vertical edge of the chip, at mid-height, for both
computations, next to a converged solution for the first one; the highest temperature
and the power of the source at the end of the second one; and the heat balance of the
last step of each computation: heat stored + heat given to the air = heat produced.

Mesh and times: the `.dgibi` file's — 33 × 33 × 2 HEX8 in the plate, 13 × 13 × 2 in the
chip; steps of 30 s for the first computation, 10 s for the second, implicit scheme.
The file runs the second one up to 600 s, where the temperature runs away.

Running::

    python validation/14_thermal/formation_pasapas_3_solution/run.py
"""

import math
import os

import pyrucast as pc

PLATE, CHIP, THICKNESS = 0.05, 0.02, 0.002  # m
MARGIN = (PLATE - CHIP) / 2.0  # m, of the plate around the chip
N_MARGIN, N_CHIP, N_THICKNESS = 10, 13, 2  # cells
PLATE_DATA = {"k": 0.32, "cp": 962.0, "rho": 1900.0}  # W/m/K, J/kg/K, kg/m³
CHIP_DATA = {"k": 36.0, "cp": 800.0, "rho": 3300.0}
H_PLATE, H_CHIP = 17.26, 27.3  # W/m²/K
T_AIR = 25.0  # °C, also the temperature at the start
T_END_1, T_END_2 = 600.0, 200.0  # s
STEP_1, STEP_2 = 30.0, 10.0  # s
POINT = [MARGIN, MARGIN, 1.5 * THICKNESS]  # the point read
Q_0 = 1.0 / (CHIP * CHIP * THICKNESS)  # W/m³, for 1 W in the chip
ACTIVATION = 0.15 * 1.6e-19 / 1.38e-23  # K, energy / Boltzmann constant
# The file's table: every 10 °C from 0 to 1000 °C, linear in between.
SOURCE = [
    (t, Q_0 * math.exp(ACTIVATION / (T_AIR + 273.0) - ACTIVATION / (t + 273.0)))
    for t in (10.0 * i for i in range(101))
]


def main(out: str | None = None) -> dict[str, float]:
    # The interface between the plate and the chip, and the plate around it.
    coords = pc.Coords(3)
    xs = [0.0, MARGIN, MARGIN + CHIP, PLATE]
    a, b, c, d = (coords.add_node([x, MARGIN, THICKNESS]) for x in xs)
    front = (
        pc.mesh.line(a, b, N_MARGIN)
        | pc.mesh.line(b, c, N_CHIP)
        | pc.mesh.line(c, d, N_MARGIN)
    )
    middle = pc.mesh.extrude(front, [0.0, CHIP, 0.0], N_CHIP)
    back = pc.mesh.elements_on(
        pc.mesh.border(middle),
        pc.mesh.points_on_plane(middle, [0.0, MARGIN + CHIP, 0.0], [0.0, 1.0, 0.0]),
    )
    interface = middle[1:2]
    around = (
        pc.mesh.extrude(front, [0.0, -MARGIN, 0.0], N_MARGIN)
        | middle[0:1]
        | middle[2:3]
        | pc.mesh.extrude(back, [0.0, MARGIN, 0.0], N_MARGIN)
    )
    plate = pc.mesh.consolidate(
        pc.mesh.extrude(around | interface, [0.0, 0.0, -THICKNESS], N_THICKNESS)
    )
    chip = pc.mesh.extrude(interface, [0.0, 0.0, THICKNESS], N_THICKNESS)

    def face(part, z):
        """The horizontal face of ``part`` at the height ``z``."""
        nodes = pc.mesh.points_on_plane(part, [0.0, 0.0, z], [0.0, 0.0, 1.0])
        return pc.mesh.elements_on(pc.mesh.skin(part), nodes)

    plate_faces = pc.mesh.consolidate(face(plate, 0.0) | around)
    chip_face = pc.mesh.consolidate(face(chip, 2.0 * THICKNESS))

    fes = pc.FiniteElementSpace(plate | chip)
    chip_fes = fes[1:2]
    faces_fes = pc.FiniteElementSpace(plate_faces | chip_face)
    conduction = pc.model.heat_conduction(fes)
    model = conduction | pc.model.boundary_transfer(faces_fes, conduction, ["T"])
    materials = pc.element_field.material_field_per_sub_model(
        model,
        [
            list(PLATE_DATA.items()),
            list(CHIP_DATA.items()),
            [("h_T", H_PLATE), ("a_ext_T", T_AIR)],
            [("h_T", H_CHIP), ("a_ext_T", T_AIR)],
        ],
    )
    nodes = pc.mesh.consolidate(pc.mesh.to_poi1(plate | chip))
    start = pc.NodeField(nodes, ["T"]) + T_AIR
    source = pc.model.flux(chip_fes, conduction, "q")
    settings = {
        "model": model,
        "materials": materials,
        "initial": {"temperature": start},
        # For a given source the problem is linear: one solve gives a step.
        "heat_scheme": "linear",
    }

    # First computation: the source is constant.
    density = pc.element_field.material_field(source, [("phi_q", Q_0)])
    constant = settings | {
        "times": [STEP_1 * i for i in range(round(T_END_1 / STEP_1) + 1)],
        "loads": pc.node_field.external_forces(source, density),
    }
    pc.stepping.step_by_step(constant)

    # Second computation: the source is read at the temperature of the end of the step.
    # With `coherence`, each step is computed again, with the source of the temperature
    # just found, until the temperature no longer changes.
    law = pc.Evolution(SOURCE, abscissa_type="T", ordinate_type="phi_q")

    def source_at(temperature):
        """The nodal heat of the chip at ``temperature``, the table read at the nodes."""
        at_nodes = law.interpolate_node_field(
            pc.node_field.restrict(temperature["T"], chip)
        )
        at_gauss = pc.element_field.interp_to_gauss(at_nodes, chip_fes)
        return pc.node_field.external_forces(source, at_gauss)

    reached = {"T": start}

    def keep_temperature(_data, _state, heat):
        reached["T"] = heat.temperature

    variable = settings | {
        "times": [STEP_2 * i for i in range(round(T_END_2 / STEP_2) + 1)],
        "hooks": {
            "after_heat": keep_temperature,
            "extra_heat_load": lambda _data, _state, _t: source_at(reached["T"]),
        },
        "coherence": True,
    }
    pc.stepping.step_by_step(variable)

    def stored_and_given(data, step):
        """The heat stored by the solid and given to the air per second, last step (W)."""
        before, after = (record["temperature"] for record in data["results"][-2:])
        change = after - before
        stored = sum(
            part["rho"] * part["cp"] * pc.measure.integral(change, "T", fes[i : i + 1])
            for i, part in enumerate((PLATE_DATA, CHIP_DATA))
        )
        rise = after - T_AIR
        given = sum(
            h * pc.measure.integral(rise, "T", faces_fes[i : i + 1])
            for i, h in enumerate((H_PLATE, H_CHIP))
        )
        return stored / step + given

    point = chip.nearest_node(POINT)

    def temperature_at(data, step, t):
        return data["results"][round(t / step)]["temperature"].value(point, "T")

    last = variable["results"][-1]["temperature"]
    power = source_at(last).sum("q")
    values = {"balance_1": stored_and_given(constant, STEP_1)}
    for t in (60.0, 300.0, 600.0):
        values[f"T1_{t:.0f}"] = temperature_at(constant, STEP_1, t)
    values["balance_2"] = stored_and_given(variable, STEP_2) / power
    for t in (100.0, 200.0):
        values[f"T2_{t:.0f}"] = temperature_at(variable, STEP_2, t)
    values["T2_max"] = last.max("T")
    values["P2_200"] = power

    if out:
        curves = pc.Evolution.empty()
        for data, step in ((constant, STEP_1), (variable, STEP_2)):
            history = [(t, temperature_at(data, step, t)) for t in data["times"]]
            curves = curves | pc.SubEvolution(history)
        curves.plot(
            x_label="t (s)",
            y_label="T (°C)",
            title="formation_pasapas_3 — T of the chip: 1 W (zone 0), source Q(T) (zone 1)",
            save=os.path.join(out, "T.svg"),
        )
    return values


if __name__ == "__main__":
    print(main("."))
