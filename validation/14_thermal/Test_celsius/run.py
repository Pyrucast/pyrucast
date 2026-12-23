"""Test_celsius — power that heats a disc, in degrees Celsius and in kelvins, QUA8.

Problem: a disc of radius 0.1 m, insulated, is at 25 °C. Its node nearest to the centre
is held at 100 °C from t = 0, and the disc warms up to a uniform 100 °C. The computation
is made twice, with every temperature in degrees Celsius, then in kelvins (T + 273.15).

Compared: the power supplied by the held node, which must be the same in both
computations at every step (the `.dgibi` file's test); the energy supplied up to
t = 40000 s, next to ρ·c·π·R²·75; the energy supplied up to t = 4000 s, next to the heat
the disc has gained, ∫ρ·c·(T − 25).

Mesh and times: a free mesh of QUA8 inside a circle of 50 segments, as in the `.dgibi`
file, with 100 steps of 400 s, implicit scheme.

Running::

    python validation/14_thermal/Test_celsius/run.py
"""

import math
import os

import pyrucast as pc

RADIUS, N_CIRCLE = 0.1, 50  # m, segments
K, RHO, CP = 10.0, 1000.0, 1000.0  # W/m/K, kg/m³, J/kg/K
T_START, T_HELD = 25.0, 100.0  # °C
KELVIN = 273.15  # temperature of 0 °C, in kelvins
DT, N_STEPS = 400.0, 100  # s
TIMES = [DT * i for i in range(N_STEPS + 1)]
STEP_READ = 10  # t = 4000 s
PRECISION = 1e-5  # of the iterations, relative, as in the `.dgibi` file


def main(out: str | None = None) -> dict[str, float]:
    coords = pc.Coords(2)
    centre = coords.add_node([0.0, 0.0])
    circle = pc.mesh.circle(centre, [0.0, 0.0, 1.0], RADIUS, N_CIRCLE)
    disc = pc.mesh.pave_surface(circle, "QUA8")
    # The paver leaves the middle nodes of the boundary on the chords: put them on
    # the circle.
    chord_distance = RADIUS * math.cos(math.pi / N_CIRCLE)
    for cell in pc.mesh.points_on_sphere(disc, [0.0, 0.0], chord_distance)[0]:
        x, y = cell[0].position()
        cell[0].set_position([x * RADIUS / chord_distance, y * RADIUS / chord_distance])
    held_node = disc.nearest_node([0.0, 0.0])

    fes = pc.FiniteElementSpace(disc)
    conduction = pc.model.heat_conduction(fes)
    held = pc.model.dirichlet(pc.mesh.poi1_from_nodes([held_node]), conduction, "T")
    model = conduction | held
    materials = pc.element_field.material_field(
        model, [("k", K), ("rho", RHO), ("cp", CP)]
    )

    def heat(zero_celsius):
        """The temperatures and the powers at every instant, when 0 °C is written
        ``zero_celsius``."""
        imposed = pc.NodeField(held.multiplier_mesh(), ["imposed"])
        imposed = imposed + (T_HELD + zero_celsius)
        data = {
            "model": model,
            "times": TIMES,
            "materials": materials,
            "loads": pc.Evolution(
                [(TIMES[0], imposed), (TIMES[-1], imposed)], abscissa_type="t"
            ),
            "initial": {
                "temperature": pc.NodeField(disc, ["T"]) + (T_START + zero_celsius)
            },
            "precision": PRECISION,
        }
        pc.stepping.step_by_step(data)
        results = data["results"]
        # No power at t = 0: the node is held from the first step on.
        powers = [0.0] + [record["reactions"].sum("q") for record in results[1:]]
        return [record["temperature"] for record in results], powers

    temperatures, powers = heat(0.0)
    _, powers_kelvin = heat(KELVIN)

    # The implicit scheme supplies the power of the end of a step during the whole step.
    energy_read = DT * sum(powers[: STEP_READ + 1])
    rise = temperatures[STEP_READ] - T_START
    gained = RHO * CP * pc.measure.integral(rise, "T", fes)

    if out:
        pc.Evolution(list(zip(TIMES[1:], powers[1:], strict=True))).plot(
            x_label="t (s)",
            y_label="power (W/m)",
            title="Test_celsius — power supplied by the held node",
            save=os.path.join(out, "power.svg"),
        )
    return {
        "power_gap": max(
            abs(a - b) for a, b in zip(powers_kelvin, powers, strict=True)
        ),
        "E_end": DT * sum(powers),
        "balance_gap": energy_read / gained - 1.0,
        "E_4000": energy_read,
        "P_400": powers[1],
        "T_min_4000": temperatures[STEP_READ].min("T"),
    }


if __name__ == "__main__":
    print(main("."))
