"""snap — a shallow truss of two bars snaps through, in large displacements.

Problem: two bars (E = 2.1e11 Pa, section 0.05 m²) lean on each other at P1, 1 m
above their supports, 10 m on each side. A vertical force pushes P1 down. The
force the truss carries rises, falls through zero when the bars lie flat, reaches
its opposite, then rises again: P1 has gone to the other side. By symmetry only
one bar is computed. Reference: the closed form of the path. With y the height of
P1, a the half-span, h the initial height and L² = a² + h², a bar of
Green–Lagrange strain gives the force F = E A (h² − y²) y / (2 L³), whose two
limit points, at y = ±h/√3, are ±E A h³ / (3 √3 L³).

The load is found at each step from the descent of P1, 0.075 m per step
(automatic control), so the path goes past the two limit points.

Mesh: the `.dgibi` file's — one SEG2.

Running::

    python validation/02_buckling/snap/run.py
"""

import os

import pyrucast as pc

E, AREA = 2.1e11, 0.05
SPAN, HEIGHT = 10.0, 1.0
FORCE = 12.5e5  # downward force on P1 per unit time
T_END = 2.0
DESCENT = 0.075  # descent of P1 in one step
READ_AT = {4: "r_030", 12: "r_090", 16: "r_120", 24: "r_180"}  # step -> quantity


def main(out: str | None = None) -> dict[str, float]:
    coords = pc.Coords(2)
    p1 = coords.add_node([0.0, HEIGHT])
    p2 = coords.add_node([SPAN, 0.0])
    mesh = pc.mesh.line(p1, p2, 1)
    top = pc.mesh.poi1_from_nodes([p1])
    support = pc.mesh.poi1_from_nodes([p2])

    bar = pc.model.truss(pc.FiniteElementSpace(mesh), strain_measure="green_lagrange")
    model = (
        bar
        | pc.model.dirichlet(top, bar, "u_x")
        | pc.model.dirichlet(support, bar, "u_x")
        | pc.model.dirichlet(support, bar, "u_y")
    )
    materials = pc.element_field.material_field(model, [("E", E), ("A", AREA)])
    push = pc.NodeField(top, [("f_y", -FORCE)])

    # The path, step after step: descent of P1 and vertical reaction at P2.
    descents, reactions = [0.0], [0.0]

    def descent_of_p1(_data, _state, increment, _elastic):
        return -increment.value(p1, "u_y")

    def store(_data, state):
        # `constraint_forces` is what the bar exerts on its supports.
        descents.append(-state.solution.value(p1, "u_y"))
        reactions.append(-state.constraint_forces.value(p2, "f_y"))

    data = {
        "model": model,
        "times": [0.0, T_END],
        "materials": materials,
        # The force on P1 follows the time. It is upward, so the time is
        # negative, while P1 is between the level of the supports and 1 m below.
        "loads": pc.Evolution(
            [(-T_END, push * -T_END), (T_END, push * T_END)], abscissa_type="t"
        ),
        "automatic": True,
        "automatic_target": DESCENT,
        "hooks": {"automatic_measure": descent_of_p1, "after_step": store},
    }
    pc.stepping.step_by_step(data)

    before_flat = [r for w, r in zip(descents, reactions, strict=True) if w < HEIGHT]
    values = {
        "r_min": min(reactions) * 1e-6,
        "r_max": max(before_flat) * 1e-6,
        "w_end": descents[-1],
    }
    for step, key in READ_AT.items():
        values[key] = reactions[step] * 1e-6

    if out:
        path = [(w, r * 1e-6) for w, r in zip(descents, reactions, strict=True)]
        pc.SubEvolution(path).plot(
            x_label="descent of P1 (m)",
            y_label="vertical reaction at P2 (MN)",
            title="snap — force carried by one bar as P1 goes down",
            save=os.path.join(out, "path.svg"),
        )
    return values


if __name__ == "__main__":
    print(main("."))
