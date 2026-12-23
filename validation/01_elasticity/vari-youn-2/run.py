"""vari-youn-2 — bar in tension, Young's modulus varying during the computation, QUA4.

Problem: a bar 10 m long, of section 1 m², is held at one end and pulled at the
other by a force that grows linearly from 0 to F = 9.9e9 N at t = 1. During the
same time its Young's modulus falls linearly from E0 = 2e11 Pa to a tenth of it.
The modulus is given as a law E(LDPL) of a loading parameter LDPL, prescribed in
the whole bar, which grows linearly from 0 to 1.8.

Reference: the stress is the present modulus times the total strain, so that

    u(t) = F(t) L / (E(t) S),   F(t) = F t,   E(t) = E0 (1 − 0.9 t)

in small displacements, with ν = 0 (plane strain is then simple tension).

Compared: the displacement of the end at the five computed instants, and its
largest gap to the formula (the `.dgibi` file's test).

Mesh and times: the `.dgibi` file's — one QUA4, five steps of 0.2.

Running::

    python validation/01_elasticity/vari-youn-2/run.py
"""

import os

import pyrucast as pc

LENGTH, HEIGHT = 10.0, 1.0  # m, for a thickness of 1 m
NU = 0.0
YOUNG = [(-2.0, 4e11), (2.0, 0.0)]  # (LDPL, Pa), linear in between
LDPL_END = 1.8  # at t = 1
FORCE = 9.9e9  # N, at t = 1
TIMES = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]


def exact(t: float) -> float:
    """The displacement of the end at time ``t``."""
    young = 2e11 - 1e11 * LDPL_END * t
    return FORCE * t * LENGTH / (young * HEIGHT)


def main(out: str | None = None) -> dict[str, float]:
    coords = pc.Coords(2)
    a = coords.add_node([0.0, 0.0])
    b = coords.add_node([0.0, HEIGHT])
    held = pc.mesh.line(a, b, 1)
    bar = pc.mesh.extrude(held, [LENGTH, 0.0], 1)
    end = bar.nearest_node([LENGTH, 0.0])
    pulled = pc.mesh.line(end, bar.nearest_node([LENGTH, HEIGHT]), 1)

    fes = pc.FiniteElementSpace(bar)
    elasticity = pc.model.elasticity(fes, "plane_strain")
    model = (
        elasticity
        | pc.model.dirichlet(held, elasticity, "u_x")
        | pc.model.dirichlet(pc.mesh.poi1_from_nodes([a]), elasticity, "u_y")
    )
    traction = pc.model.flux(pc.FiniteElementSpace(pulled), elasticity, "f_x")
    density = pc.element_field.material_field(traction, [("phi_f_x", FORCE / HEIGHT)])
    force = pc.node_field.external_forces(traction, density)

    data = {
        "model": model,
        "times": TIMES,
        # All but the Young's modulus.
        "materials": pc.element_field.material_field(model, [("nu", NU)]),
        "material_laws": pc.Evolution(
            YOUNG, abscissa_type="LDPL", ordinate_type="E", support=fes
        ),
        "variables": pc.Evolution(
            [
                (0.0, pc.ElementField(fes, [("LDPL", 0.0)])),
                (1.0, pc.ElementField(fes, [("LDPL", LDPL_END)])),
            ],
            abscissa_type="t",
        ),
        "loads": pc.Evolution([(0.0, force * 0.0), (1.0, force)], abscissa_type="t"),
    }
    pc.stepping.step_by_step(data)

    computed = [record["displacement"].value(end, "u_x") for record in data["results"]]
    values = {
        "gap_max": max(abs(u - exact(t)) for t, u in zip(TIMES, computed, strict=True))
    }
    for i, u in enumerate(computed[1:], start=1):
        values[f"u_{i}"] = u

    if out:
        fine = [i / 50 for i in range(51)]
        (
            pc.SubEvolution([(LDPL_END * t, exact(t)) for t in fine])
            | pc.SubEvolution(
                [(LDPL_END * t, u) for t, u in zip(TIMES, computed, strict=True)]
            )
        ).plot(
            x_label="LDPL",
            y_label="u_x of the end (m)",
            title="vari-youn-2 — exact (zone 0), the steps joined by lines (zone 1)",
            save=os.path.join(out, "u.svg"),
        )
    return values


if __name__ == "__main__":
    print(main("."))
