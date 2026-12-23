"""formation_debutant_2_thermique — a holed plate, from conduction to radiation, HEX20.

Problem: a steel plate 20 mm thick, with one rounded end and a hole in it. The wall of
the hole is held at 250 °C and 40 kW/m² leave by the straight end. Four computations:

1. steady, with these two conditions only;
2. steady, with a heat source in a band of the plate and air at −80 °C under it;
3. transient, from 0 °C, the conditions of 2 being applied little by little;
4. the same as 3, one face of the plate also radiating to a medium at −140 °C.

Compared: the heat balance of the two steady computations, whose exact values are
known, and the temperature at the four points of the `.dgibi` file, a to d.

Mesh: the `.dgibi` file's — 640 HEX20, two layers through the thickness. Times: 20 steps
of 750 s, where the file takes 100 steps of 150 s, to keep the run short; implicit scheme
iterated at each step.

Running::

    python validation/14_thermal/formation_debutant_2_thermique/run.py
"""

import os

import pyrucast as pc

LENGTH, HEIGHT, THICKNESS = 0.3, 0.1, 0.02  # m, along x (up to the hole), z, y
RADIUS = 0.035  # m, of the hole
X_RING = LENGTH - HEIGHT / 2  # m, where the cells around the hole begin
N_LENGTH, N_HEIGHT, N_RING, N_LAYERS = 20, 10, 3, 2  # cells
K, RHO, CP = 50.0, 7800.0, 420.0  # W/m/K, kg/m³, J/kg/K
T_HOLE = 250.0  # °C
FLUX = -40e3  # W/m², entering by the straight end
SOURCE = 2.6e6  # W/m³
SOURCE_BAND = (0.33 * LENGTH, 0.51 * LENGTH)  # m, the cells between these two x
H, T_AIR = 240.0, -80.0  # W/m²/K, °C
EMISSIVITY, T_FAR = 0.9, -140.0  # -, °C
SIGMA = 5.673e-8  # W/m²/K⁴, Cast3M's Stefan-Boltzmann constant
ZERO = 273.15  # K, 0 °C: the radiation needs absolute temperatures
STEP, N_STEPS = 750.0, 20  # s
# (time, part of the hole's temperature, part of the flux and of the source)
HISTORY = [
    (0.0, 0.0, 0.0),
    (1500.0, 1.0, 0.0),
    (4500.0, 1.0, 0.0),
    (7500.0, 1.0, 1.0),
    (15000.0, 1.0, 1.0),
]


def main(out: str | None = None) -> dict[str, float]:
    # A rectangle, then a ring of cells between the hole and the contour around it.
    coords = pc.Coords(3)
    centre = coords.add_node([LENGTH, 0.0, HEIGHT / 2])
    ring_top = coords.add_node([X_RING, 0.0, HEIGHT])
    ring_low = coords.add_node([X_RING, 0.0, 0.0])
    low = coords.add_node([LENGTH, 0.0, 0.0])
    tip = coords.add_node([LENGTH + HEIGHT / 2, 0.0, HEIGHT / 2])
    top = coords.add_node([LENGTH, 0.0, HEIGHT])
    joint = pc.mesh.line(ring_top, ring_low, N_HEIGHT, "SEG3")
    rectangle = pc.mesh.extrude(joint, [-X_RING, 0.0, 0.0], N_LENGTH)
    contour = pc.mesh.consolidate(
        joint
        | pc.mesh.line(ring_low, low, N_HEIGHT // 2, "SEG3")
        | pc.mesh.arc(low, centre, tip, N_HEIGHT, "SEG3")
        | pc.mesh.arc(tip, centre, top, N_HEIGHT, "SEG3")
        | pc.mesh.line(top, ring_top, N_HEIGHT // 2, "SEG3")
    )
    hole = pc.mesh.project_on_sphere(contour, [LENGTH, 0.0, HEIGHT / 2], RADIUS)
    ring = pc.mesh.sweep(hole, contour, N_RING)
    section = pc.mesh.consolidate(rectangle | ring)
    plate = pc.mesh.extrude(section, [0.0, THICKNESS, 0.0], N_LAYERS)

    # The parts of the plate that receive a condition.
    skin = pc.mesh.consolidate(pc.mesh.skin(plate))
    origin = [0.0, 0.0, 0.0]
    end = pc.mesh.elements_on(
        skin, pc.mesh.points_on_plane(plate, origin, [1.0, 0.0, 0.0])
    )
    underside = pc.mesh.elements_on(
        skin, pc.mesh.points_on_plane(plate, origin, [0.0, 0.0, 1.0])
    )
    side = pc.mesh.elements_on(
        skin, pc.mesh.points_on_plane(plate, [0.0, THICKNESS, 0.0], [0.0, 1.0, 0.0])
    )
    wall = pc.mesh.points_on_cylinder(
        plate,
        [LENGTH, 0.0, HEIGHT / 2],
        [LENGTH, THICKNESS, HEIGHT / 2],
        RADIUS,
    )
    in_band = pc.mesh.select(
        pc.node_field.positions(plate),
        ge=SOURCE_BAND[0],
        le=SOURCE_BAND[1],
        components=["X"],
    )
    band = pc.mesh.elements_on(plate, in_band)

    conduction = pc.model.heat_conduction(pc.FiniteElementSpace(plate))
    held = pc.model.dirichlet(wall, conduction, "T")
    air = pc.model.boundary_transfer(
        pc.FiniteElementSpace(underside), conduction, ["T"]
    )
    radiation = pc.model.radiation(pc.FiniteElementSpace(side), conduction)
    flux = pc.model.flux(pc.FiniteElementSpace(end), conduction, "q")
    source = pc.model.flux(pc.FiniteElementSpace(band), conduction, "q")
    densities = pc.element_field.material_field(
        flux, [("phi_q", FLUX)]
    ) | pc.element_field.material_field(source, [("phi_q", SOURCE)])
    materials = pc.element_field.material_field(
        conduction | air,
        [("k", K), ("rho", RHO), ("cp", CP), ("h_T", H), ("a_ext_T", T_AIR)],
    )
    unit = pc.NodeField(held.multiplier_mesh(), ["imposed"]) + 1.0

    # Point b and point c are the nodes nearest to those the `.dgibi` file asks for.
    points = {
        "a": plate.nearest_node([0.0, THICKNESS / 2, 0.0]),
        "b": plate.nearest_node([0.45 * LENGTH, THICKNESS / 2, HEIGHT]),
        "c": plate.nearest_node([0.8 * LENGTH, THICKNESS / 2, HEIGHT / 2]),
        "d": plate.nearest_node([LENGTH + HEIGHT / 2, THICKNESS / 2, HEIGHT / 2]),
    }
    values = {}

    # 1. Steady conduction. The heat the hole gives is the reaction to its temperature.
    temperature = pc.solver.solve(
        pc.matrix.stiffness(conduction | held, materials),
        pc.node_field.external_forces(flux, densities) | (unit * T_HOLE),
    )
    values["heat_1"] = -temperature.sum("lambda")
    values["Ta_1"] = temperature.value(points["a"], "T")

    # 2. Steady conduction, source and convection.
    temperature = pc.solver.solve(
        pc.matrix.stiffness(conduction | air | held, materials),
        pc.node_field.external_forces(flux | source | air, densities | materials)
        | (unit * T_HOLE),
    )
    from_air = pc.node_field.external_forces(air, materials).sum("q") - (
        pc.matrix.stiffness(air, materials) * temperature
    ).sum("q")
    values["heat_2"] = from_air - temperature.sum("lambda")
    values["Tb_2"] = temperature.value(points["b"], "T")

    # 3 and 4. Transient, without then with radiation, in kelvins.
    heat = pc.node_field.external_forces(flux | source, densities)
    loads = pc.Evolution(
        [
            (t, (unit * (ZERO + part * T_HOLE)) | (heat * heat_part))
            for t, part, heat_part in HISTORY
        ],
        abscissa_type="t",
    )
    times = [STEP * i for i in range(N_STEPS + 1)]
    curves = pc.Evolution.empty()
    for number, model in (
        (3, conduction | air | held),
        (4, conduction | air | radiation | held),
    ):
        data = {
            "model": model,
            "times": times,
            "materials": pc.element_field.material_field(
                model,
                [
                    ("k", K),
                    ("rho", RHO),
                    ("cp", CP),
                    ("h_T", H),
                    ("a_ext_T", T_AIR + ZERO),
                    ("emis", EMISSIVITY),
                    ("T_inf", T_FAR + ZERO),
                    ("sigma", SIGMA),
                ],
            ),
            "loads": loads,
            "initial": {"temperature": pc.NodeField(plate, ["T"]) + ZERO},
        }
        pc.stepping.step_by_step(data)
        history = {
            name: [r["temperature"].value(node, "T") - ZERO for r in data["results"]]
            for name, node in points.items()
        }
        values[f"Tb_{number}_4500"] = history["b"][times.index(4500.0)]
        for name in ("a", "b") if number == 3 else ("a", "b", "c", "d"):
            values[f"T{name}_{number}_15000"] = history[name][-1]
        for ordinates in history.values():
            curves = curves | pc.SubEvolution(list(zip(times, ordinates, strict=True)))

    if out:
        curves.plot(
            x_label="t (s)",
            y_label="T (°C)",
            title="formation_debutant_2_thermique — T at a, b, c, d without radiation "
            "(zones 0 to 3), with it (4 to 7)",
            save=os.path.join(out, "T.svg"),
        )
        side.plot(
            title="formation_debutant_2_thermique — T of the radiating face, "
            "t = 15000 s (°C)",
            field=data["results"][-1]["temperature"]["T"] + -ZERO,
            component="T",
            cmap="viridis",
            smooth=2,
            view=(90.0, 0.0, 1.0),  # facing the plate
            save=os.path.join(out, "T_end.svg"),
        )
    return values


if __name__ == "__main__":
    print(main("."))
