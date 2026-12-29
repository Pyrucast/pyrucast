"""vari-youn-1 — bar in tension, Young's modulus depending on the displacement, QUA4.

Problem: a bar 10 m long, of section 1 m², is held at one end and pulled at the
other by a force that grows linearly from 0 to F = 9.9e9 N at t = 1. Its Young's
modulus falls with the displacement u of the pulled end: E(u) = E0 + E1 u, with
E0 = 2e11 Pa and E1 = −1e11 Pa/m. At the end of each step, the displacement
reached is put in the variable LDPL that the modulus reads: the modulus of a step
is that of the displacement of the step before.

References: in small displacements, with ν = 0 (plane strain is then simple
tension), the exact displacement is the smaller root of

    E1 u² + E0 u = F t L / S

and the one expected at step n, with the modulus one step late, is

    u_n = F t_n L / (E(u_{n−1}) S),   u_0 = 0

Compared: the displacement of the end at the five steps with u_n, and its largest
gap to the exact one with the value the `.dgibi` file expects for five steps.

Mesh and times: the `.dgibi` file's — one QUA4, five steps of 0.2.

Running::

    python validation/01_elasticity/vari-youn-1/run.py
"""

import math
import os

import pyrucast as pc

LENGTH, HEIGHT = 10.0, 1.0  # m, for a thickness of 1 m
NU = 0.0
E0, E1 = 2e11, -1e11  # Pa, Pa/m
FORCE = 9.9e9  # N, at t = 1
TIMES = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]


def exact(t: float) -> float:
    """The displacement of the end at time ``t``, the modulus being that of ``t``."""
    delta = E0**2 + 4.0 * E1 * FORCE * t * LENGTH / HEIGHT
    return (math.sqrt(delta) - E0) / (2.0 * E1)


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

    def read_displacement(_data, state):
        """The modulus of the next step is read at the displacement just reached."""
        u = state.solution.value(end, "u_x")
        return {"variables": pc.ElementField(fes, [("LDPL", u)])}

    data = {
        "model": model,
        "times": TIMES,
        # All but the Young's modulus.
        "materials": pc.element_field.material_field(model, [("nu", NU)]),
        "material_laws": pc.Evolution(
            [(u, E0 + E1 * u) for u in (-1.0, 1.0)],
            abscissa_type="LDPL",
            ordinate_type="E",
            support=fes,
        ),
        "variables": pc.ElementField(fes, [("LDPL", 0.0)]),
        "loads": pc.Evolution([(0.0, force * 0.0), (1.0, force)], abscissa_type="t"),
        "hooks": {"after_step": read_displacement},
    }
    pc.stepping.step_by_step(data)

    computed = [record["displacement"].value(end, "u_x") for record in data["results"]]
    values = {
        "gap_max": max(abs(u - exact(t)) for t, u in zip(TIMES, computed, strict=True))
    }
    for i, u in enumerate(computed[1:], start=1):
        values[f"u_{i}"] = u

    if out:
        fine = [i / 100 for i in range(101)]
        (
            pc.SubEvolution([(FORCE * t / 1e9, exact(t)) for t in fine])
            | pc.SubEvolution(
                [(FORCE * t / 1e9, u) for t, u in zip(TIMES, computed, strict=True)]
            )
        ).plot(
            x_label="force (GN)",
            y_label="u_x of the end (m)",
            title="vari-youn-1 — exact (zone 0), the steps joined by lines (zone 1)",
            save=os.path.join(out, "u.svg"),
        )
    return values


if __name__ == "__main__":
    print(main("."))
