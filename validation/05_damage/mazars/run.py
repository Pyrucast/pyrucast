"""mazars — a concrete test piece pulled beyond its strength, Mazars damage law.

Problem: a unit square in plane stress (E = 31e9 Pa, ν = 0.2) is stretched along
y by a displacement equal to the time t, from 0 to 5e-4; its sides are free. The
strain is the same everywhere, so ε_yy = t and the only stress is σ_yy.
Reference, analytical: in uniaxial tension the equivalent strain of the law is
ε_yy itself, and beyond the threshold ε_d0

    D = 1 − ε_d0 (1 − A_t) / ε − A_t exp(−B_t (ε − ε_d0)),   σ_yy = (1 − D) E ε.

Mesh: the `.dgibi` file's — one QUA4.

Running::

    python validation/05_damage/mazars/run.py
"""

import math
import os

import pyrucast as pc

E, NU = 31e9, 0.2
EPS_D0 = 1e-4  # strain at which damage starts
A_T, B_T = 1.0, 10000.0  # tension
A_C, B_C = 1.2, 1500.0  # compression
# The displacement imposed on the side y = 1 is the time.
TIMES = [0.0, *(1e-4 + 25e-6 * i for i in range(17))]
READ_AT = {1: 1, 5: 2, 9: 3, 17: 5}  # step -> imposed strain, in 1e-4


def exact_damage(strain):
    return (
        1.0 - EPS_D0 * (1.0 - A_T) / strain - A_T * math.exp(-B_T * (strain - EPS_D0))
    )


def exact_stress(strain):
    return (1.0 - exact_damage(strain)) * E * strain


def main(out: str | None = None) -> dict[str, float]:
    coords = pc.Coords(2)
    p1 = coords.add_node([0.0, 0.0])
    p2 = coords.add_node([1.0, 0.0])
    bottom = pc.mesh.line(p1, p2, 1)
    square = pc.mesh.extrude(bottom, [0.0, 1.0], 1)
    top = pc.mesh.points_on_plane(square, [0.0, 1.0], [0.0, 1.0])

    law = pc.model.mazars(pc.FiniteElementSpace(square), "plane_stress")
    pull = pc.model.dirichlet(top, law, "u_y")
    model = (
        law
        | pull
        | pc.model.dirichlet(pc.mesh.to_poi1(bottom), law, "u_y")
        | pc.model.dirichlet(pc.mesh.poi1_from_nodes([p1]), law, "u_x")
    )
    materials = pc.element_field.material_field(
        model,
        [
            ("E", E),
            ("nu", NU),
            ("eps_d0", EPS_D0),
            ("A_t", A_T),
            ("B_t", B_T),
            ("A_c", A_C),
            ("B_c", B_C),
        ],
    )
    unit = pc.NodeField(pull.multiplier_mesh(), ["imposed"]) + 1.0
    data = {
        "model": model,
        "times": TIMES,
        "materials": materials,
        "loads": pc.Evolution([(0.0, unit * 0.0), (1.0, unit)], abscissa_type="t"),
    }
    pc.stepping.step_by_step(data)

    # The force on the pulled side, of area 1, is the mean stress.
    values = {}
    stresses = [0.0]
    for i, record in enumerate(data["results"][1:], start=1):
        reactions = record["reactions"]
        stresses.append(
            sum(reactions.value(top.node(0, k, 0), "f_y") for k in range(2))
        )
        if i in READ_AT:
            values[f"syy_{READ_AT[i]}"] = stresses[i] * 1e-6
            values[f"d_{READ_AT[i]}"] = record["behaviour"].max("damage")
    values["err1"] = max(
        abs(stress / exact_stress(strain) - 1.0)
        for strain, stress in zip(TIMES[1:], stresses[1:], strict=True)
    )

    if out:
        # The analytical curve is drawn halfway between the steps: both stay visible.
        halfway = [EPS_D0, *(strain + 12.5e-6 for strain in TIMES[1:-1])]
        exact = [exact_stress(strain) for strain in halfway]
        curves = pc.Evolution.empty()
        for xs, ys in ((halfway, exact), (TIMES, stresses)):
            points = [(x * 1e4, y * 1e-6) for x, y in zip(xs, ys, strict=True)]
            curves = curves | pc.SubEvolution(points)
        curves.plot(
            x_label="strain ε_yy (1e-4)",
            y_label="stress σ_yy (MPa)",
            title="mazars — analytical curve (zone 0) and computed curve (zone 1)",
            save=os.path.join(out, "curves.svg"),
        )
    return values


if __name__ == "__main__":
    print(main("."))
