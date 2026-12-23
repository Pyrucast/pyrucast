"""solvmec_04 — a notched bar in tension breaks by damage, Mazars law, QUA4.

Problem: a bar of 1 m × 0.1 m in plane stress, with a shallow circular notch in
the middle of its upper side, is stretched by 90 µm in 100 steps. The material
follows the Mazars damage law: the damage gathers under the notch, then the bar
breaks from one step to the next. Reference: the same computation by PASAPAS,
the general solver of Cast3M.

Mesh: the `.dgibi` file's — 21 × 3 QUA4; the upper nodes of the notch are moved down
onto the circle, the other nodes stay where they are.

Running::

    python validation/04_behaviour_laws/solvmec_04/run.py
"""

import math
import os

import pyrucast as pc

LENGTH, HEIGHT = 1.0, 0.1  # m
N_LENGTH, N_HEIGHT = 21, 3
NOTCH_WIDTH, NOTCH_DEPTH = 0.1, 0.01  # m
RADIUS = NOTCH_DEPTH / 2.0 + NOTCH_WIDTH**2 / (8.0 * NOTCH_DEPTH)
E, NU = 1e9, 0.3
EPS_D0 = 1e-5  # strain at which damage starts
A_T, B_T = 1.0, 1e4  # tension
A_C, B_C = 1.2, 1.5e3  # compression
STRETCH = 9e-5  # m, at t = 1
N_STEPS = 100
PRECISION = 1e-8  # at which the iterations of a step stop
FORCE_AT = (30, 60, 77, 90, 100)  # steps whose force is returned, t = step / 100
DAMAGE_AT = (30, 60, 76, 100)  # steps whose largest damage is returned
BROKEN = 1000.0  # N, the bar is broken once its force has fallen below


def bar_without_notch(displacement):
    """Force in the uniform bar: σ = E ε exp(−B_t (ε − ε_d0)) beyond ε_d0 (A_t = 1)."""
    strain = displacement / LENGTH
    return E * HEIGHT * strain * math.exp(-B_T * max(strain - EPS_D0, 0.0))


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
    solid = pc.model.mazars(fes, "plane_stress")
    pull = pc.model.dirichlet(right, solid, "u_x")
    model = (
        solid
        | pc.model.dirichlet(left, solid, "u_x")
        | pc.model.dirichlet(bottom, solid, "u_y")
        | pull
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
    imposed = pc.NodeField(pull.multiplier_mesh(), ["imposed"])
    stretching = pc.Evolution(
        [(0.0, imposed + 0.0), (1.0, imposed + STRETCH)], abscissa_type="t"
    )
    data = {
        "model": model,
        "times": [n / N_STEPS for n in range(N_STEPS + 1)],
        "materials": materials,
        "loads": stretching,
        "precision": PRECISION,
        "strain_precision": PRECISION,
    }
    pc.stepping.step_by_step(data)

    times, forces, damages = [0.0], [0.0], [0.0]
    for record in data["results"][1:]:
        reactions = pc.node_field.restrict(record["reactions"], left)
        times.append(record["time"])
        forces.append(-reactions.sum("f_x"))
        damages.append(record["behaviour"].max("damage"))

    values = {f"force_{n}": forces[n] for n in FORCE_AT}
    values |= {f"damage_{n}": damages[n] for n in DAMAGE_AT}
    values["last_sound"] = max(
        t for t, force in zip(times, forces, strict=True) if force > BROKEN
    )

    if out:
        uniform = [
            (STRETCH * 1e6 * t, bar_without_notch(STRETCH * t) / 1e3) for t in times
        ]
        notched = [
            (STRETCH * 1e6 * t, force / 1e3)
            for t, force in zip(times, forces, strict=True)
        ]
        (pc.SubEvolution(uniform) | pc.SubEvolution(notched)).plot(
            x_label="displacement of the right side (µm)",
            y_label="force (kN)",
            title="solvmec_04 — force: uniform bar without notch (zone 0), "
            "computed (zone 1)",
            save=os.path.join(out, "force.svg"),
        )
    return values


if __name__ == "__main__":
    print(main("."))
