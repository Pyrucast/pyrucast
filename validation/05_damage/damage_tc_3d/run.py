"""damage_tc_3d — a concrete cube pulled along one axis, damage law with two variables.

Problem: a cube of side 1 m (E = 36e9 Pa, ν = 0.2) is stretched along z by an
imposed displacement; its sides are free. The strain is the same everywhere, so
ε_zz is the displacement and the only stress is σ_zz. Load case 1 stretches the
cube up to 4e-4; load case 3 stretches it three times, further each time, and
nearly closes it in between.
Reference, exact: with ε_max the largest strain reached so far and x = E ε_max / f_t,

    d⁺ = 1 − exp(A_t (1 − x)) / x  once x > 1,   σ_zz = (1 − d⁺) E ε_zz.

Mesh: the `.dgibi` file's — one CUB8.

Running::

    python validation/05_damage/damage_tc_3d/run.py
"""

import os

import pyrucast as pc

E, NU = 36e9, 0.2
F_T = 3.3e6  # tensile strength
G_F = 300.0  # fracture energy, J/m²
LENGTH = 0.5  # characteristic length the `.dgibi` file computes
A_T = 1.0 / (G_F * E / (LENGTH * F_T**2) - 0.5)
# The law requires both compression parameters; the cube is never compressed, so
# their values have no effect.
F_C, A_C = 25e6, 1.0

STEP = 0.02  # time step of both load cases
# Imposed displacement at the times 0, 1, 2...
PULL = [0.0, 4e-4]  # load case 1
CYCLES = [0.0, 1.5e-4, 9.5e-6, 2e-4, 3e-5, 2.5e-4]  # load case 3


def stretch(displacements):
    """Pull the cube: its strain, stress and damage d⁺ at every step."""
    coords = pc.Coords(3)
    p1 = coords.add_node([0.0, 0.0, 0.0])
    p2 = coords.add_node([1.0, 0.0, 0.0])
    bottom = pc.mesh.extrude(pc.mesh.line(p1, p2, 1), [0.0, 1.0, 0.0], 1)
    cube = pc.mesh.extrude(bottom, [0.0, 0.0, 1.0], 1)
    top = pc.mesh.points_on_plane(cube, [0.0, 0.0, 1.0], [0.0, 0.0, 1.0])

    law = pc.model.damage_tc(pc.FiniteElementSpace(cube), "full_3d")
    pull = pc.model.dirichlet(top, law, "u_z")
    model = (
        law
        | pull
        | pc.model.dirichlet(pc.mesh.to_poi1(bottom), law, "u_z")
        | pc.model.dirichlet(pc.mesh.poi1_from_nodes([p1]), law, "u_x")
        | pc.model.dirichlet(pc.mesh.poi1_from_nodes([p1, p2]), law, "u_y")
    )
    materials = pc.element_field.material_field(
        model,
        [
            ("E", E),
            ("nu", NU),
            ("f_t", F_T),
            ("f_c", F_C),
            ("A_t", A_T),
            ("A_c", A_C),
        ],
    )
    unit = pc.NodeField(pull.multiplier_mesh(), ["imposed"]) + 1.0
    load = [(float(t), unit * u) for t, u in enumerate(displacements)]
    steps = round((len(displacements) - 1) / STEP)
    data = {
        "model": model,
        "times": [STEP * i for i in range(steps + 1)],
        "materials": materials,
        "loads": pc.Evolution(load, abscissa_type="t"),
    }
    pc.stepping.step_by_step(data)

    # The cube has a side of 1: the displacement of its top is the strain, the
    # force on its top the stress.
    strains, stresses, damages = [0.0], [0.0], [0.0]
    for record in data["results"][1:]:
        tops = [top.node(0, k, 0) for k in range(4)]
        strains.append(record["displacement"].value(tops[0], "u_z"))
        stresses.append(sum(record["reactions"].value(n, "f_z") for n in tops))
        damages.append(record["behaviour"].max("d_plus"))
    return strains, stresses, damages


def main(out: str | None = None) -> dict[str, float]:
    strains_1, stresses_1, damages_1 = stretch(PULL)
    strains_3, stresses_3, damages_3 = stretch(CYCLES)

    values = {
        "d_end": damages_1[50],
        "s_peak": stresses_1[12] * 1e-6,
        "s_2": stresses_1[25] * 1e-6,
        "d_2": damages_1[25],
        "s_end": stresses_1[50] * 1e-6,
        "cyc_s_t2": stresses_3[100] * 1e-6,
        "cyc_s_t4": stresses_3[200] * 1e-6,
        "cyc_d_t4": damages_3[200],
        "cyc_s_t5": stresses_3[250] * 1e-6,
    }

    if out:
        # A curve goes one way along its abscissa: one curve per stretch or release.
        curves = pc.Evolution.empty()
        branches = [(strains_1, stresses_1)]
        for i in range(0, 250, 50):
            branches.append((strains_3[i : i + 51], stresses_3[i : i + 51]))
        for xs, ys in branches:
            points = [(x * 1e4, y * 1e-6) for x, y in zip(xs, ys, strict=True)]
            curves = curves | pc.SubEvolution(points)
        curves.plot(
            x_label="strain ε_zz (1e-4)",
            y_label="stress σ_zz (MPa)",
            title="load case 1 (zone 0) and the five branches of load case 3 (zones 1 to 5)",
            save=os.path.join(out, "curves.svg"),
        )
    return values


if __name__ == "__main__":
    print(main("."))
