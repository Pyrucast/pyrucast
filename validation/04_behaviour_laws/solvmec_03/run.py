"""solvmec_03 — relaxation of a notched bar that creeps by Norton's law, QUA4.

Problem: a bar of 1 m × 0.1 m in plane stress, with a shallow circular notch in
the middle of its upper side, is stretched by 5 mm in 100 s, then held at this
length up to 1000 s. The material creeps at the rate ṗ = A σ_eq^n: the stress
rises, then relaxes. Reference: the same computation by PASAPAS, the general
solver of Cast3M.

Mesh: the `.dgibi` file's — 51 × 3 QUA4; the upper nodes of the notch are moved down
onto the circle, the other nodes stay where they are.

Running::

    python validation/04_behaviour_laws/solvmec_03/run.py
"""

import math
import os

import pyrucast as pc

LENGTH, HEIGHT = 1.0, 0.1  # m
N_LENGTH, N_HEIGHT = 51, 3
NOTCH_WIDTH, NOTCH_DEPTH = 0.1, 0.01  # m
RADIUS = NOTCH_DEPTH / 2.0 + NOTCH_WIDTH**2 / (8.0 * NOTCH_DEPTH)
E, NU = 1e9, 0.3
A, N = 3e-13, 1.2  # AF1, AF2: ṗ = A σ_eq^n
K = A ** (-1.0 / N)  # the same law written ṗ = (σ_eq / K)^n
STRETCH, T_STRETCH, T_END = 5e-3, 100.0, 1000.0  # m, s, s
TIMES = [10.0 * i for i in range(101)]
READ_AT = (100.0, 300.0, 1000.0)


def bar_without_notch():
    """(t, force) of the uniform bar, σ' = E (ε' − A σ^n), by small explicit steps."""
    dt = 0.1
    stress, curve = 0.0, [(0.0, 0.0)]
    for i in range(1, round(T_END / dt) + 1):
        rate = STRETCH / LENGTH / T_STRETCH if i * dt <= T_STRETCH else 0.0
        middle = stress + dt / 2.0 * E * (rate - A * stress**N)
        stress += dt * E * (rate - A * middle**N)
        if i % 10 == 0:
            curve.append((i * dt, stress * HEIGHT / 1e3))
    return curve


def main(out: str | None = None) -> dict[str, float]:
    coords = pc.Coords(2)
    lower_side = pc.mesh.line(
        coords.add_node([0.0, 0.0]), coords.add_node([LENGTH, 0.0]), N_LENGTH
    )
    bar = pc.mesh.extrude(lower_side, [0.0, HEIGHT], N_HEIGHT)
    left = pc.mesh.points_on_line(bar, [0.0, 0.0], [0.0, HEIGHT])
    right = pc.mesh.points_on_line(bar, [LENGTH, 0.0], [LENGTH, HEIGHT])
    bottom = pc.mesh.points_on_line(bar, [0.0, 0.0], [LENGTH, 0.0])
    top = pc.mesh.points_on_line(bar, [0.0, HEIGHT], [LENGTH, HEIGHT])
    for i in range(top.cell_count):
        node = top.node(0, i, 0)
        x = node.position()[0]
        offset = x - LENGTH / 2.0
        if abs(offset) < NOTCH_WIDTH / 2.0:
            centre_y = HEIGHT - NOTCH_DEPTH + RADIUS
            node.set_position([x, centre_y - math.sqrt(RADIUS**2 - offset**2)])

    fes = pc.FiniteElementSpace(bar)
    creep = pc.model.creep_norton(fes, "plane_stress")
    pull = pc.model.dirichlet(right, creep, "u_x")
    model = (
        creep
        | pc.model.dirichlet(left, creep, "u_x")
        | pc.model.dirichlet(bottom, creep, "u_y")
        | pull
    )
    materials = pc.element_field.material_field(
        model, [("E", E), ("nu", NU), ("K", K), ("n", N)]
    )
    imposed = pc.NodeField(pull.multiplier_mesh(), ["imposed"])
    stretching = pc.Evolution(
        [
            (0.0, imposed + 0.0),
            (T_STRETCH, imposed + STRETCH),
            (T_END, imposed + STRETCH),
        ],
        abscissa_type="t",
    )
    data = {
        "model": model,
        "times": TIMES,
        "materials": materials,
        "loads": stretching,
    }
    pc.stepping.step_by_step(data)

    values = {}
    curve = [(0.0, 0.0)]
    for record in data["results"]:
        if record["time"] == 0.0:
            continue
        reactions = pc.node_field.restrict(record["reactions"], left)
        force = -reactions.sum("f_x") / 1e3
        curve.append((record["time"], force))
        if record["time"] in READ_AT:
            values[f"force_{record['time']:.0f}"] = force
            values[f"creep_{record['time']:.0f}"] = record["behaviour"].max("p")

    if out:
        (pc.SubEvolution(bar_without_notch()) | pc.SubEvolution(curve)).plot(
            x_label="t (s)",
            y_label="force (kN)",
            title="solvmec_03 — force: uniform bar without notch (zone 0), "
            "computed (zone 1)",
            save=os.path.join(out, "force.svg"),
        )
    return values


if __name__ == "__main__":
    print(main("."))
