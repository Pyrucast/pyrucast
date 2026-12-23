"""dynacontact — elastic body thrown on two rigid supports.

Problem: a steel body on two feet falls at 1 m/s towards a rigid floor, without gravity.
The left foot, 0.015 mm above the floor, touches it first; the right one, 2 mm above,
touches it later. The floor pushes the feet back but does not hold them.
Reference: the mechanical energy, kinetic and elastic, which the rigid supports leave
equal to the kinetic energy given at the start.

Mesh: the one Cast3M draws, copied node by node — 14 QUA4 and 2 TRI3, 30 nodes.

Running::

    python validation/12_dynamics/dynacontact/run.py
"""

import os

import pyrucast as pc

E, NU, RHO = 2e11, 0.3, 7800.0
SPEED = 1.0  # downwards
GAP_LEFT, GAP_RIGHT = 1.5e-5, 2e-3  # height of each foot above the floor
STEP, STEPS = 1e-5, 500
# The sides of the body, counterclockwise: first corner and number of elements.
SIDES = [
    ((0.0, GAP_LEFT), 2),
    ((1.0, GAP_LEFT), 2),
    ((1.0, 1.0), 6),
    ((4.0, 1.0), 2),
    ((4.0, GAP_RIGHT), 2),
    ((5.0, GAP_RIGHT), 2),
    ((5.0, 1.1), 10),
    ((0.0, 1.1), 2),
]
# The two nodes inside, one in each leg; they come after the 28 of the sides.
INSIDE = [(5.0 / 9.0, 0.594451111111111), (4.5, 0.53225)]
LEFT_FOOT, RIGHT_FOOT = (0, 1, 2), (12, 13, 14)
LEFT_LEG = [(27, 0, 1, 28), (28, 1, 2, 3), (28, 4, 24, 25), (26, 27, 28, 25)]
RIGHT_LEG = [(11, 12, 13, 29), (29, 13, 14, 15), (29, 15, 16, 17), (10, 11, 29, 17)]
BEAM = [(23 - i, 24 - i, 4 + i, 5 + i) for i in range(6)]
TRIANGLES = [(28, 3, 4), (10, 17, 18)]
WORK = [("u_x", "f_x"), ("u_y", "f_y")]


def main(out: str | None = None) -> dict[str, float]:
    coords = pc.Coords(2)
    points = []
    for i, ((x, y), n) in enumerate(SIDES):
        x_next, y_next = SIDES[(i + 1) % len(SIDES)][0]
        for k in range(n):
            points.append((x + (x_next - x) * k / n, y + (y_next - y) * k / n))
    nodes = [coords.add_node([x, y]) for x, y in points + INSIDE]
    quadrangles = pc.Mesh(coords, "QUA4")
    for cell in LEFT_LEG + RIGHT_LEG + BEAM:
        quadrangles.unit().add_cell([nodes[i] for i in cell])
    triangles = pc.Mesh(coords, "TRI3")
    for cell in TRIANGLES:
        triangles.unit().add_cell([nodes[i] for i in cell])
    body = quadrangles | triangles
    left_foot = pc.mesh.poi1_from_nodes([nodes[i] for i in LEFT_FOOT])
    right_foot = pc.mesh.poi1_from_nodes([nodes[i] for i in RIGHT_FOOT])

    solid = pc.model.elasticity(pc.FiniteElementSpace(body), "plane_strain")
    left_support = pc.model.dirichlet(left_foot, solid, "u_y", sense=">=")
    right_support = pc.model.dirichlet(right_foot, solid, "u_y", sense=">=")
    model = solid | left_support | right_support
    materials = pc.element_field.material_field(
        model, [("E", E), ("nu", NU), ("rho", RHO)]
    )
    floor = left_support.constraint_rhs(
        [(nodes[i], -GAP_LEFT) for i in LEFT_FOOT]
    ) | right_support.constraint_rhs([(nodes[i], -GAP_RIGHT) for i in RIGHT_FOOT])
    data = {
        "model": model,
        "times": [k * STEP for k in range(STEPS + 1)],
        "materials": materials,
        "loads": floor,
        "dynamics": True,
        "initial": {
            "velocity": pc.NodeField(body.to_poi1(), [("u_x", 0.0), ("u_y", -SPEED)])
        },
    }
    pc.stepping.step_by_step(data)

    stiffness = pc.matrix.stiffness(solid, materials)
    mass = pc.matrix.mass(solid, materials)
    energy, momentum, crossing = [], [], []
    for record in data["results"]:
        u, v = record["displacement"], record["velocity"]
        kinetic = 0.5 * pc.measure.xty(v, mass * v, WORK)
        elastic = 0.5 * pc.measure.xty(u, stiffness * u, WORK)
        energy.append(kinetic + elastic)
        momentum.append((mass * v).sum("f_y"))
        crossing.append(-GAP_LEFT - u.restrict(left_foot).min("u_y"))
        crossing.append(-GAP_RIGHT - u.restrict(right_foot).min("u_y"))
    body_mass = -momentum[0] / SPEED
    after_left = round(1e-3 / STEP)  # t = 1 ms: the left foot has left the floor
    first_contact = data["results"][2]  # t = 0.02 ms
    last = data["results"][-1]

    if out:
        body.plot(
            view=(0.0, 90.0, 1.0),  # facing the plane of the body
            title="dynacontact — the body, its left foot 0.015 mm above the floor, "
            "its right foot 2 mm above",
            save=os.path.join(out, "mesh.svg"),
        )
        times = [1e3 * record["time"] for record in data["results"]]
        computed = pc.SubEvolution(list(zip(times, energy, strict=True)))
        exact = pc.SubEvolution([(time, energy[0]) for time in times])
        (computed | exact).plot(
            x_label="t (ms)",
            title="dynacontact — energy of the body (J/m): computed (zone 0), exact (zone 1)",
            save=os.path.join(out, "energy.svg"),
        )
    return {
        "energy_1": energy[after_left],
        "energy_5": energy[-1],
        "crossing": max(crossing),
        "force_first": first_contact["reactions"].restrict(left_foot).sum("f_y"),
        "v_mean_1": momentum[after_left] / body_mass,
        "v_mean_5": momentum[-1] / body_mass,
        "uy_P1": last["displacement"].value(nodes[0], "u_y"),
    }


if __name__ == "__main__":
    print(main("."))
