"""formation_debutant_3_mecanique — a holed plate, from elasticity to plasticity, HEX20.

Problem: a steel plate 20 mm thick, clamped at its straight end, carries a mass of
2500 kg hung in its hole, near the other end. Five computations:

6. elastic, the weight being given in three ways: a force at the lowest point of the
   hole, a pressure on the lower half of the hole, a vertical traction on this half;
7. elastic, the vertical traction and the expansion of the plate, heated as in
   `formation_debutant_2_thermique` (its computation 4, with radiation, at 15000 s);
8. the same, with an expansion coefficient that varies along the plate;
9.1 perfectly plastic, the traction and the temperature of 8 growing together from zero;
9.2 the same, with a yield stress that falls with the temperature.

Compared: the vertical reaction of the clamp in 6, whose exact value is known; the
deflection of the rounded end; the largest stress and plastic strain.

Mesh: the `.dgibi` file's — 640 HEX20, two layers through the thickness. The 20 steps of
the file in 9.1 and 9.2. The temperature is computed first, in 13 steps where the file of
the thermal part takes 100, to keep the run short.

Running::

    python validation/15_thermo_mechanics/formation_debutant_3_mecanique/run.py
"""

import math
import os

import pyrucast as pc

LENGTH, HEIGHT, THICKNESS = 0.3, 0.1, 0.02  # m, along x (up to the hole), z, y
RADIUS = 0.035  # m, of the hole
X_RING = LENGTH - HEIGHT / 2  # m, where the cells around the hole begin
N_LENGTH, N_HEIGHT, N_RING, N_LAYERS = 20, 10, 3, 2  # cells

# The heating, as in formation_debutant_2_thermique.
K, RHO, CP = 50.0, 7800.0, 420.0  # W/m/K, kg/m³, J/kg/K
T_HOLE = 250.0  # °C
FLUX = -40e3  # W/m², entering by the straight end
SOURCE = 2.6e6  # W/m³
SOURCE_BAND = (0.33 * LENGTH, 0.51 * LENGTH)  # m, the cells between these two x
H, T_AIR = 240.0, -80.0  # W/m²/K, °C
EMISSIVITY, T_FAR = 0.9, -140.0  # -, °C
SIGMA = 5.673e-8  # W/m²/K⁴, Cast3M's Stefan-Boltzmann constant
ZERO = 273.15  # K, 0 °C: the radiation needs absolute temperatures
# (time in s, part of the hole's temperature, part of the flux and of the source)
HISTORY = [
    (0.0, 0.0, 0.0),
    (1500.0, 1.0, 0.0),
    (4500.0, 1.0, 0.0),
    (7500.0, 1.0, 1.0),
    (15000.0, 1.0, 1.0),
]
HEATING_TIMES = [0.0, 1500.0, 4500.0, *(7500.0 + 750.0 * i for i in range(11))]  # s

E, NU, ALPHA = 200e9, 0.3, 1e-5  # Pa, -, 1/°C
T_REF = 0.0  # °C
SIGMA_Y = 250e6  # Pa
WEIGHT = 2500.0 * 9.81  # N
PRESSURE = WEIGHT / (math.pi * RADIUS * THICKNESS)  # Pa, on the lower half of the hole
# (°C, part of the yield stress left at this temperature)
SOFTENING = [
    (0.0, 1.0),
    (100.0, 0.99),
    (150.0, 0.98),
    (200.0, 0.94),
    (215.0, 0.9),
    (230.0, 0.8),
    (235.0, 0.4),
    (240.0, 0.33),
    (250.0, 0.28),
    (275.0, 0.23),
    (300.0, 0.2),
]
TIMES = [20.0 * i for i in range(6)]  # of 9.1 and 9.2, the loads growing up to the last
MAGNIFICATION = 20.0  # of the displacement, on the figure


def plate_mesh(coords: pc.Coords) -> pc.Mesh:
    """A rectangle, then a ring of cells between the hole and the contour around it."""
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
    return pc.mesh.extrude(section, [0.0, THICKNESS, 0.0], N_LAYERS)


def heated_plate(
    plate: pc.Mesh, end: pc.Mesh, underside: pc.Mesh, side: pc.Mesh, wall: pc.Mesh
) -> pc.NodeField:
    """The temperature (°C) at 15000 s, computed in kelvins because of the radiation."""
    in_band = pc.mesh.select(
        pc.node_field.positions(plate),
        ge=SOURCE_BAND[0],
        le=SOURCE_BAND[1],
        components=["X"],
    )
    band = pc.mesh.elements_on(plate, in_band)
    conduction = pc.model.heat_conduction(pc.FiniteElementSpace(plate))
    held = pc.model.dirichlet(wall, conduction, "T")
    model = (
        conduction
        | pc.model.boundary_transfer(
            pc.FiniteElementSpace(underside), conduction, ["T"]
        )
        | pc.model.radiation(pc.FiniteElementSpace(side), conduction)
        | held
    )
    flux = pc.model.flux(pc.FiniteElementSpace(end), conduction, "q")
    source = pc.model.flux(pc.FiniteElementSpace(band), conduction, "q")
    heat = pc.node_field.external_forces(
        flux | source,
        pc.element_field.material_field(flux, [("phi_q", FLUX)])
        | pc.element_field.material_field(source, [("phi_q", SOURCE)]),
    )
    unit = pc.NodeField(held.multiplier_mesh(), ["imposed"]) + 1.0
    data = {
        "model": model,
        "times": HEATING_TIMES,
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
        "loads": pc.Evolution(
            [
                (t, (unit * (ZERO + part * T_HOLE)) | (heat * heat_part))
                for t, part, heat_part in HISTORY
            ],
            abscissa_type="t",
        ),
        "initial": {"temperature": pc.NodeField(plate, ["T"]) + ZERO},
    }
    pc.stepping.step_by_step(data)
    return data["results"][-1]["temperature"]["T"] + -ZERO


def clamped(law: pc.Model, end_nodes: pc.Mesh) -> pc.Model:
    """``law`` with the three displacements held at zero on ``end_nodes``."""
    return (
        law
        | pc.model.dirichlet(end_nodes, law, "u_x")
        | pc.model.dirichlet(end_nodes, law, "u_y")
        | pc.model.dirichlet(end_nodes, law, "u_z")
    )


def main(out: str | None = None) -> dict[str, float]:
    coords = pc.Coords(3)
    plate = plate_mesh(coords)
    origin = [0.0, 0.0, 0.0]
    skin = pc.mesh.consolidate(pc.mesh.skin(plate))
    end_nodes = pc.mesh.points_on_plane(plate, origin, [1.0, 0.0, 0.0])
    end = pc.mesh.elements_on(skin, end_nodes)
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
    lower_nodes = pc.mesh.select(
        pc.node_field.positions(wall), le=HEIGHT / 2 + 1e-9, components=["Z"]
    )
    lower_half = pc.mesh.elements_on(skin, lower_nodes)
    lowest = plate.nearest_node([LENGTH, THICKNESS / 2, HEIGHT / 2 - RADIUS])
    tip = plate.nearest_node([LENGTH + HEIGHT / 2, THICKNESS / 2, HEIGHT / 2])

    fes = pc.FiniteElementSpace(plate)
    temperature = pc.element_field.interp_to_gauss(
        heated_plate(plate, end, underside, side, wall), fes
    )
    values = {}

    # 6. Elastic, the weight given in three ways.
    solid = pc.model.elasticity(fes, "full_3d")
    model = clamped(solid, end_nodes)
    materials = pc.element_field.material_field(
        solid, [("E", E), ("nu", NU), ("alpha", ALPHA)]
    )
    stiffness = pc.matrix.stiffness(model, materials)
    held_z = model[-1:].multiplier_mesh()  # the last condition of the clamp, on u_z
    half_space = pc.FiniteElementSpace(lower_half)
    pressure = pc.model.flux(half_space, solid, "n")
    traction = pc.model.flux(half_space, solid, "f_z")
    # The normal of the skin points into the hole: the pressure acts against it.
    pushed = pc.element_field.material_field(pressure, [("phi_n", -PRESSURE)])
    pulled = pc.element_field.material_field(traction, [("phi_f_z", -PRESSURE)])
    weight = pc.node_field.external_forces(traction, pulled)
    loads = {
        "force": pc.NodeField(pc.mesh.poi1_from_nodes([lowest]), ["f_z"]) + -WEIGHT,
        "pressure": pc.node_field.external_forces(pressure, pushed),
        "traction": weight,
    }
    for name, forces in loads.items():
        u = pc.solver.solve(stiffness, forces)
        values[f"rz_6_{name}"] = -u.restrict(held_z).sum("lambda")
        values[f"uz_6_{name}"] = u.value(tip, "u_z") * 1e3
    stress = pc.element_field.elastic_stress(
        solid, pc.element_field.strain(solid, u, materials), materials
    )
    values["vm_6"] = pc.element_field.von_mises(solid, stress).max() * 1e-6

    # 7 and 8. The same with the thermal expansion, then with α(x), given at the nodes.
    x = pc.node_field.positions(plate, ["X"]).rename_component("X", "alpha")
    bump = (((x + -LENGTH / 2) * (5.0 / LENGTH)) ** 2 * -1.0).exp()
    expansion = pc.element_field.interp_to_gauss((bump * 3.0 + 1.0) * ALPHA, fes)
    elastic = pc.element_field.material_field(solid, [("E", E), ("nu", NU)])
    varying = pc.element_field.consolidate(elastic | expansion)
    for number, data in ((7, materials), (8, varying)):
        dilation = pc.element_field.thermal_strain(solid, temperature, data, T_REF)
        # The forces that would stretch the plate as much as the heating does.
        blocked = pc.element_field.elastic_stress(solid, dilation, data)
        heating = pc.node_field.internal_forces(solid, blocked, u, data)
        u = pc.solver.solve(
            stiffness, heating + pc.node_field.restrict_like(weight, heating)
        )
        values[f"uz_{number}"] = u.value(tip, "u_z") * 1e3
    stress = pc.element_field.elastic_stress(
        solid, pc.element_field.strain(solid, u, varying) - dilation, varying
    )
    values["vm_8"] = pc.element_field.von_mises(solid, stress).max() * 1e-6

    # 9.1 and 9.2. Perfectly plastic, with a constant yield stress, then σ_y(T).
    plastic = pc.model.plasticity_perfect(fes, "full_3d")
    softening = pc.Evolution(
        [(t, part * SIGMA_Y) for t, part in SOFTENING],
        abscissa_type="T",
        ordinate_type="sigma_y",
        support=fes,
    )
    constant = pc.element_field.material_field(
        plastic, [("E", E), ("nu", NU), ("sigma_y", SIGMA_Y)]
    )
    common = {
        "model": clamped(plastic, end_nodes),
        "times": TIMES,
        "loads": pc.Evolution(
            [(TIMES[0], weight * 0.0), (TIMES[-1], weight)], abscissa_type="t"
        ),
        "variables": pc.Evolution(
            [(TIMES[0], temperature * 0.0), (TIMES[-1], temperature)],
            abscissa_type="t",
        ),
        "t_ref": T_REF,
    }
    for number, material in (
        ("9_1", {"materials": pc.element_field.consolidate(constant | expansion)}),
        ("9_2", {"materials": varying, "material_laws": softening}),
    ):
        data = common | material
        pc.stepping.step_by_step(data)
        last = data["results"][-1]
        values[f"uz_{number}"] = last["displacement"].value(tip, "u_z") * 1e3
        values[f"p_{number}"] = last["behaviour"].max("p") * 100.0

    if out:
        deformed = coords.add_config("deformed")
        pc.coords.displace_from(
            last["displacement"] * MAGNIFICATION, coords.active, deformed
        )
        plastic_strain = pc.node_field.to_nodes(
            last["behaviour"].filter_components("p")
        )
        with coords.in_config(deformed):
            side.plot(
                title="formation_debutant_3_mecanique — 9.2, plastic strain p (%) on the "
                f"deformed plate (displacements × {MAGNIFICATION:.0f})",
                field=plastic_strain * 100.0,
                component="p",
                cmap="viridis",
                smooth=2,
                view=(90.0, 0.0, 1.0),  # facing the plate
                save=os.path.join(out, "p_end.svg"),
            )
    return values


if __name__ == "__main__":
    print(main("."))
