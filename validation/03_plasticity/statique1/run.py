"""statique1 — clamped beam bent past its elastic limit, perfect plasticity, HEX8.

Problem: a beam of length 15 m, width 0.3 m (y) and depth 0.6 m (z), clamped at
x = 0, is bent by its weight and by a force of 10 kN on its end. The material is
elastic, perfectly plastic. The whole load is applied in one step. The moment at
the clamped end is 1.22 times the moment at which the material yields, and 0.81
times the largest moment the section can carry: the beam yields near its
clamped end only. Reference: beam theory, whose curvature is known for a
rectangular section in perfect plasticity, integrated along the beam.

Mesh: the `.dgibi` file's — 100 × 4 × 8 HEX8 (length, width, depth).

Running::

    python validation/03_plasticity/statique1/run.py
"""

import math
import os

import pyrucast as pc

LENGTH, WIDTH, DEPTH = 15.0, 0.3, 0.6
N_LENGTH, N_WIDTH, N_DEPTH = 100, 4, 8
E, NU, SIGMA_Y = 40e9, 0.2, 25e6
WEIGHT = 2e3 * 9.81  # N/m³
END_FORCE = 1e4  # N, downwards
PRECISION = 1e-4  # largest residual, relative to the largest force


def beam_stress(x, z):
    """σ_xx of beam theory in the yielded part of the beam, z from the bottom."""
    s = LENGTH - x
    moment = WEIGHT * WIDTH * DEPTH * s**2 / 2.0 + END_FORCE * s
    elastic_moment = SIGMA_Y * WIDTH * DEPTH**2 / 6.0
    # Half-depth of the core that stays elastic.
    core = DEPTH / 2.0 * math.sqrt(3.0 - 2.0 * moment / elastic_moment)
    return SIGMA_Y * max(-1.0, min(1.0, (z - DEPTH / 2.0) / core))


def main(out: str | None = None) -> dict[str, float]:
    coords = pc.Coords(3)
    origin = coords.add_node([0.0, 0.0, 0.0])
    side = coords.add_node([0.0, WIDTH, 0.0])
    section = pc.mesh.extrude(
        pc.mesh.line(origin, side, N_WIDTH), [0.0, 0.0, DEPTH], N_DEPTH
    )
    beam = pc.mesh.extrude(section, [LENGTH, 0.0, 0.0], N_LENGTH)
    clamped = pc.mesh.points_on_plane(beam, [0.0, 0.0, 0.0], [1.0, 0.0, 0.0])
    end = pc.mesh.points_on_plane(beam, [LENGTH, 0.0, 0.0], [1.0, 0.0, 0.0])
    end_centre = beam.nearest_node([LENGTH, WIDTH / 2.0, DEPTH / 2.0])

    fes = pc.FiniteElementSpace(beam)
    plasticity = pc.model.plasticity_perfect(fes, "full_3d")
    model = plasticity
    for variable in plasticity.primal_vars():
        model = model | pc.model.dirichlet(clamped, plasticity, variable)
    materials = pc.element_field.material_field(
        model, [("E", E), ("nu", NU), ("sigma_y", SIGMA_Y)]
    )

    # The weight, and the end force shared equally between the nodes of the end.
    distributed = pc.model.flux(fes, plasticity, "f_z")
    weight = pc.node_field.external_forces(
        distributed,
        pc.element_field.material_field(distributed, [("phi_f_z", -WEIGHT)]),
    )
    pull = pc.NodeField(end, ["f_z"]) - END_FORCE / end.cell_count
    forces = weight + pc.node_field.restrict_like(pull, weight)

    data = {
        "model": model,
        "times": [0.0, 1.0],
        "materials": materials,
        "loads": pc.Evolution([(0.0, forces * 0.0), (1.0, forces)], abscissa_type="t"),
        "precision": PRECISION,
    }
    pc.stepping.step_by_step(data)
    result = data["results"][-1]
    behaviour, reactions = result["behaviour"], result["reactions"]
    deflection = -result["displacement"].value(end_centre, "u_z")

    # The same beam without plasticity.
    elastic = pc.solver.solve(pc.matrix.stiffness(model, materials), forces)

    moment = 0.0
    for i in range(clamped.cell_count):
        node = clamped.node(0, i, 0)
        moment -= node.position()[2] * reactions.value(node, "f_x")

    points = pc.node_field.positions(beam).interp_to_gauss(fes)
    yielded = behaviour["p"].mask(gt=0.0).rename_component("p", "X")

    values = {
        "deflection": deflection * 1e3,
        "plastic_part": (deflection + elastic.value(end_centre, "u_z")) * 1e3,
        "moment": moment * 1e-3,
        "zone": (points["X"] * yielded).max("X"),
        "p_max": behaviour.max("p"),
        "sxx_max": behaviour.max("sigma_xx") * 1e-6,
    }

    if out:
        # The column of Gauss points nearest to the clamped end and to one side.
        x_0, y_0 = points.min("X"), points.min("Y")
        computed = []
        for cell in range(beam.cell_count):
            for gauss in range(8):
                x, y, z = (points[0].value(cell, gauss, axis) for axis in "XYZ")
                if math.isclose(x, x_0) and math.isclose(y, y_0):
                    stress = behaviour[0].value(cell, gauss, "sigma_xx")
                    computed.append((z, stress * 1e-6))
        theory = [
            (z, beam_stress(x_0, z) * 1e-6) for z in (DEPTH * i / 60 for i in range(61))
        ]
        (pc.SubEvolution(sorted(computed)) | pc.SubEvolution(theory)).plot(
            x_label="height z in the section (m)",
            y_label="σ_xx (MPa)",
            title="statique1 — σ_xx at the clamped end: computed (zone 0), "
            "beam theory (zone 1)",
            save=os.path.join(out, "stress.svg"),
        )
    return values


if __name__ == "__main__":
    print(main("."))
