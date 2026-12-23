"""pilotage_indirect_1 — a bar in tension breaks in one place and springs back.

Problem: a bar 1 m long and 0.1 m high, in plane stress, is pulled by its right
edge. It is elastic (E = 1e9 Pa, ν = 0) but for one column of cells out of 29,
at mid-length, which follows the Mazars damage law. The damage grows in this
column only; the rest of the bar unloads and shortens more than the column
opens, so the displacement of the right edge goes back while the force falls. No
imposed displacement can follow this branch: the displacement is found at each
step from a condition on the strain (indirect control).

Reference, in closed form: the stress σ is the same all along the bar. With ε
the strain of the column, beyond the threshold ε_d0 (A_t = 1),

    σ = E ε exp(−B_t (ε − ε_d0)),   F = σ H,   u = (σ / E) (L − L_d) + ε L_d,

L_d = L / 29 being the length of the column. Each step adds 5e-5 to the largest
strain, so ε = 5e-5 n at step n.

Mesh: the `.dgibi` file's — 29 x 3 QUA4.

Running::

    python validation/05_damage/pilotage_indirect_1/run.py
"""

import math
import os

import pyrucast as pc

LENGTH, HEIGHT = 1.0, 0.1
NX, NY = 29, 3
MIDDLE = NX // 2  # number of the damaged column, counted from 0
E, NU = 1e9, 0.0
EPS_D0 = 1e-4  # strain at which damage starts
A_T, B_T = 1.0, 1e4  # tension
A_C, B_C = 1.2, 1.5e3  # compression
STRAIN_STEP = 5e-5  # growth of the strain in one step
N_STEPS = 24
READ_AT = (2, 5, 12, 24)  # steps whose displacement and force are returned


def exact_point(strain):
    """Displacement and force when the strain of the damaged column is ``strain``."""
    stress = E * strain * math.exp(-B_T * max(strain - EPS_D0, 0.0))
    column = LENGTH / NX
    return stress / E * (LENGTH - column) + strain * column, stress * HEIGHT


def branch(points):
    """A curve of the figure, in µm and kN."""
    return pc.SubEvolution([(u * 1e6, f * 1e-3) for u, f in points])


def main(out: str | None = None) -> dict[str, float]:
    coords = pc.Coords(2)
    corner = coords.add_node([0.0, 0.0])
    left = pc.mesh.line(corner, coords.add_node([0.0, HEIGHT]), NY)
    bar = pc.mesh.extrude(left, [LENGTH, 0.0], NX)
    right = pc.mesh.points_on_plane(bar, [LENGTH, 0.0], [1.0, 0.0])
    # The two lines of nodes that bound the damaged column.
    size = LENGTH / NX
    x = pc.node_field.positions(bar, ["X"])
    bounds = pc.mesh.select(x, gt=(MIDDLE - 0.5) * size, lt=(MIDDLE + 1.5) * size)
    column = pc.mesh.elements_on(bar, bounds)
    sound = pc.mesh.difference(bar, column)

    solid = pc.model.elasticity(
        pc.FiniteElementSpace(sound), "plane_stress"
    ) | pc.model.mazars(pc.FiniteElementSpace(column), "plane_stress")
    pull = pc.model.dirichlet(right, solid, "u_x")
    model = (
        solid
        | pull
        | pc.model.dirichlet(pc.mesh.to_poi1(left), solid, "u_x")
        | pc.model.dirichlet(pc.mesh.poi1_from_nodes([corner]), solid, "u_y")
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
    data = {
        "model": model,
        "times": [float(n) for n in range(N_STEPS + 1)],
        "materials": materials,
        # The load is the displacement of the right edge; its size is found
        # at each step so that the largest strain grows by `increment`.
        "indirect_control": {
            "load": pc.NodeField(pull.multiplier_mesh(), [("imposed", 1.0)]),
            "increment": STRAIN_STEP,
        },
    }
    pc.stepping.step_by_step(data)

    path = [(0.0, 0.0)]
    for record in data["results"][1:]:
        reactions = record["reactions"]
        force = sum(reactions.value(right.node(0, k, 0), "f_x") for k in range(NY + 1))
        path.append((record["displacement"].value(right.node(0, 0, 0), "u_x"), force))

    exact = [exact_point(STRAIN_STEP * n) for n in range(N_STEPS + 1)]
    values = {
        "err": max(
            abs(computed / expected - 1.0)
            for point, exact_one in zip(path[1:], exact[1:], strict=True)
            for computed, expected in zip(point, exact_one, strict=True)
        )
    }
    for n in READ_AT:
        values[f"u_{n}"] = path[n][0] * 1e6
        values[f"f_{n}"] = path[n][1]
    values["d_12"] = data["results"][12]["behaviour"].max("damage")

    if out:
        # A curve is drawn from left to right, so each one stops where the
        # displacement turns back: at the peak, step 2, and at step 12. The closed
        # form is drawn halfway between the steps: both stay visible.
        halfway = [exact_point(STRAIN_STEP * (n + 0.5)) for n in range(N_STEPS)]
        curves = branch(path[:3]) | branch(path[2:13]) | branch(path[12:])
        curves = curves | branch(halfway[2:12]) | branch(halfway[12:])
        curves.plot(
            x_label="displacement of the right edge (µm)",
            y_label="force (kN)",
            title="pilotage_indirect_1 — steps 0-2, 2-12, 12-24 (zones 0, 1, 2) "
            "and closed form (zones 3, 4)",
            save=os.path.join(out, "path.svg"),
        )
    return values


if __name__ == "__main__":
    print(main("."))
