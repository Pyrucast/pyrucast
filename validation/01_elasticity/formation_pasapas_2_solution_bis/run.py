"""formation_pasapas_2_solution_bis — a plate that tears off its supports, QUA8.

Problem: a quarter of a square plate with a hole at its centre, in plane strain and large
displacements. The two sides of symmetry are held along their normal, the upper side is
pulled by 5 cm, little by little; the material is elastic. After each step, the cells whose
first principal stress, at their centre, reaches 22 GPa lose the supports they touch: the
plate comes off its lower side, from the hole outwards, as if a crack ran along this side.
The cells themselves stay in the model.
Reference: none for the values. Two exact properties of the solution are checked: the lower
and the upper side pull with the same force, and the last force is that of a plate held from
the start by the supports that are left, since the material is elastic.

Compared: the force that pulls the plate, the largest principal stress, the instant when the
first supports go, the number of supports lost, the opening of the torn side.

Mesh and times: the `.dgibi` file's — 20 cells around the hole, 33 from the hole to the
outer sides, QUA8; 46 steps.

Running::

    python validation/01_elasticity/formation_pasapas_2_solution_bis/run.py
"""

import math
import os
from itertools import pairwise

import pyrucast as pc

SIDE, RADIUS = 1.0, 0.15  # m, of the quarter of the plate and of the hole
N_AROUND, N_LAYERS = 20, 33  # cells
FIRST_LAYER = 0.0106036244  # thickness of the layer at the hole, over that of the plate
GROWTH = 1.0583962934  # from one layer to the next one, going out, as in Cast3M
E, NU = 200e9, 0.3  # Pa, -
LIMIT = 22e9  # Pa, first principal stress at the centre of a cell
PULL = 0.05  # m
TIMES = [0.0] + [i / 10 for i in range(1, 7)] + [i / 100 for i in range(61, 101)]


def quarter_of_plate() -> pc.Mesh:
    """Layers of QUA8, thicker and thicker, from the hole to the outer sides."""
    coords = pc.Coords(2)
    n = 2 * N_AROUND  # half-cells
    angles = [math.pi / 2 * i / n for i in range(n + 1)]
    hole = [(RADIUS * math.cos(a), RADIUS * math.sin(a)) for a in angles]
    # Up the right side, then along the upper one.
    outside = [(SIDE, 2 * SIDE * i / n) for i in range(N_AROUND)]
    outside += [(2 * SIDE * (1 - i / n), SIDE) for i in range(N_AROUND, n + 1)]
    lines = []
    for layer in range(N_LAYERS + 1):
        s = FIRST_LAYER * (GROWTH**layer - 1.0) / (GROWTH - 1.0)
        nodes = [
            coords.add_node([(1.0 - s) * a + s * b for a, b in zip(p, q, strict=True)])
            for p, q in zip(hole, outside, strict=True)
        ]
        line = pc.Mesh(coords, "SEG3")
        for i in range(0, n, 2):
            line[0].add_cell([nodes[i], nodes[i + 2], nodes[i + 1]])
        lines.append(line)
    plate = pc.Mesh.empty()
    for inner, outer in pairwise(lines):
        plate = plate | pc.mesh.sweep(inner, outer, 1, "QUA8")
    return pc.mesh.consolidate(plate)


def main(out: str | None = None) -> dict[str, float]:
    plate = quarter_of_plate()
    lower = pc.mesh.points_on_line(plate, [0.0, 0.0], [SIDE, 0.0])
    left = pc.mesh.points_on_line(plate, [0.0, 0.0], [0.0, SIDE])
    upper = pc.mesh.points_on_line(plate, [0.0, SIDE], [SIDE, SIDE])
    elasticity = pc.model.elasticity(
        pc.FiniteElementSpace(plate), "plane_strain", strain_measure="hencky"
    )
    constants = [("E", E), ("nu", NU)]

    # The same law at the centre of each cell, where the stress is compared to the limit.
    centres = pc.FiniteElementSpace(plate, quadrature="REDUCED")
    law = pc.model.elasticity(centres, "plane_strain", strain_measure="hencky")
    law_constants = pc.element_field.material_field(law, constants)
    at_rest = pc.element_field.initial_state(law, law_constants)

    def principal_stress(u: pc.NodeField) -> pc.ElementField:
        """The first principal Cauchy stress at the centre of each cell (``sigma_1``)."""
        stress = pc.element_field.stress_measure(
            pc.element_field.integrate_behavior(
                law,
                at_rest,
                pc.element_field.strain(law, u, law_constants),
                law_constants,
            ),
            pc.element_field.deformation(u, centres, "gradient"),
            "cauchy",
        )
        return law.principal_stress(stress)["sigma_1"]

    def hold(lower: pc.Mesh, left: pc.Mesh, upper: pc.Mesh) -> dict:
        """The model and the loads of the plate held on the nodes of these three sides."""
        pull = pc.model.dirichlet(upper, elasticity, "u_y")
        imposed = pc.NodeField(pull.multiplier_mesh(), [("imposed", PULL)])
        return {
            "model": elasticity
            | pc.model.dirichlet(lower, elasticity, "u_y")
            | pc.model.dirichlet(left, elasticity, "u_x")
            | pull,
            "loads": pc.Evolution(
                [(0.0, 0.0 * imposed), (1.0, imposed)], abscissa_type="t"
            ),
        }

    held = [lower, left, upper]
    solved = []  # the model and the loads of each step

    def tear_off(data: dict, state) -> dict | None:
        """After each step: go on without the supports of the cells at the limit."""
        solved.append({"model": data["model"], "loads": data["loads"]})
        stress = principal_stress(state.solution[["u_x", "u_y"]])
        if stress.max() < LIMIT:
            return None
        torn = pc.mesh.to_poi1(stress.select(ge=LIMIT))
        held[:] = [pc.mesh.difference(side, torn) for side in held]
        return hold(*held)

    data = {
        **hold(*held),
        "times": TIMES,
        "materials": pc.element_field.material_field(elasticity, constants),
        "hooks": {"after_step": tear_off},
    }
    pc.stepping.step_by_step(data)
    results = data["results"]
    # The force of the upper side on the plate, per metre of thickness.
    pulling = [0.0]
    for record in results[1:]:
        pulling.append(record["reactions"].restrict(upper).sum("f_y"))
    holding = results[-1]["reactions"].restrict(lower).sum("f_y")
    stresses = [principal_stress(record["displacement"]) for record in results]
    supports = [entries["model"].multiplier_mesh().cell_count for entries in solved]

    # The plate held from the start by the supports of the last step.
    direct = data | solved[-1] | {"times": [i / 10 for i in range(11)], "hooks": {}}
    pc.stepping.step_by_step(direct)
    in_one_go = direct["results"][-1]["reactions"].restrict(upper).sum("f_y")

    u = results[-1]["displacement"]
    half = TIMES.index(0.5)
    values = {
        "balance": 1e-9 * (pulling[-1] + holding),
        "force_ratio": pulling[-1] / in_one_go,
        "force_half": 1e-9 * pulling[half],
        "stress_half": 1e-9 * stresses[half].max(),
        # The last step solved with every support.
        "t_first": TIMES[supports.count(supports[0])],
        "force_max": 1e-9 * max(pulling),
        "stress_max": 1e-9 * max(stress.max() for stress in stresses),
        "supports_lost": float(supports[0] - supports[-1]),
        "force_end": 1e-9 * pulling[-1],
        "opening": 1e3 * u.value(plate.nearest_node([RADIUS, 0.0]), "u_y"),
    }

    if out:
        curve = [
            (1e3 * PULL * t, 1e-9 * f) for t, f in zip(TIMES, pulling, strict=True)
        ]
        pc.Evolution(curve, abscissa_type="u", ordinate_type="F").plot(
            x_label="displacement of the upper side (mm)",
            y_label="force (GN)",
            title="formation_pasapas_2_solution_bis — force that pulls the plate",
            save=os.path.join(out, "force.svg"),
        )
        pc.coords.displace(u)
        plate.plot(
            title="formation_pasapas_2_solution_bis — first principal stress (GPa), "
            "deformed plate, t = 1",
            field=1e-9 * stresses[-1],
            component="sigma_1",
            cmap="viridis",
            view=(0.0, 90.0, 1.0),  # facing the plate
            smooth=1,  # one value per cell
            save=os.path.join(out, "stress.svg"),
        )
    return values


if __name__ == "__main__":
    print(main("."))
