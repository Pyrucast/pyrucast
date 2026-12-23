"""vari-youn-2-auto — the bar of vari-youn-2, the time steps chosen by the solver, QUA4.

Problem: the bar of `vari-youn-2`, 10 m long, of section 1 m², pulled by a force that
grows linearly from 0 to F = 9.9e9 N at t = 1 while its Young's modulus falls. The
modulus is a law E(LDPL) of a loading parameter LDPL, prescribed in the whole bar, which
grows linearly from 0 to 8. Only the instants where a result is wanted are given: the
solver chooses its own steps between them, from the number of iterations of the step
before (`adaptive_step`).

Reference: in small displacements, with ν = 0,

    u(t) = F(t) L / (E(t) S),   F(t) = F t,   E(t) = E0 (1 − 0.72 t)

Compared: the number of steps taken, the displacement of the end at t = 0.2, 0.6 and 1,
and its largest gap to the formula over the steps (the `.dgibi` file's test).

Mesh and times: the `.dgibi` file's — one QUA4, results every 0.2.

Running::

    python validation/01_elasticity/vari-youn-2-auto/run.py
"""

import pyrucast as pc

LENGTH, HEIGHT = 10.0, 1.0  # m, for a thickness of 1 m
NU = 0.0
YOUNG = [(-9.0, 3.62e11), (9.0, 3.8e10)]  # (LDPL, Pa), linear in between
LDPL_END = 8.0  # at t = 1
FORCE = 9.9e9  # N, at t = 1
TIMES = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
SHOWN = (1, 3, 5)  # the instants read


def exact(t: float) -> float:
    """The displacement of the end at time ``t``."""
    young = 2e11 - 1.8e10 * LDPL_END * t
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

    steps = []  # (t, u_x of the end) at every step taken

    def after_step(_data, state):
        steps.append((state.time, state.solution.value(end, "u_x")))

    data = {
        "model": model,
        "times": TIMES,
        "adaptive_step": True,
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
        "hooks": {"after_step": after_step},
    }
    pc.stepping.step_by_step(data)

    values = {
        "steps": float(len(steps)),
        "gap_max": max(abs(u - exact(t)) for t, u in steps),
    }
    for i in SHOWN:
        values[f"u_{i}"] = data["results"][i]["displacement"].value(end, "u_x")
    return values


if __name__ == "__main__":
    print(main("."))
