"""plas_incomp — the plastic flow keeps the volume of a cube pulled to three times its length.

Problem: a unit cube, elastic then perfectly plastic, is pulled along x by the
displacement −t imposed on its face x = 0, the face x = 1 being held, up to
t = 2. The faces z = 0 and z = 1 are held along z: the cube is in plane strain,
and it gets thinner along y only.
Reference: the plastic flow does not change the volume, which stays 1 but for
the tiny elastic change; the exact solution of a rigid, perfectly plastic
material in plane strain gives the stresses, the thickness and the plastic strain.

The volume is measured on the deformed mesh: the nodes are moved by the
displacement in a second configuration of the coordinates, where 1 is integrated.

Mesh: the `.dgibi` file's — one HEX8.

Running::

    python validation/03_plasticity/plas_incomp/run.py
"""

import pyrucast as pc

E = 2.5e11
NU = 0.499
SIGMA_Y = 5.0e6

TIMES = [0.1 * i for i in range(21)]
CHECKED = 19  # the step where the `.dgibi` file checks the volume, t = 1.9


def main(out: str | None = None) -> dict[str, float]:
    coords = pc.Coords(3)
    p1 = coords.add_node([0.0, 0.0, 0.0])
    p2 = coords.add_node([0.0, 1.0, 0.0])
    side = pc.mesh.extrude(pc.mesh.line(p1, p2, 1), [0.0, 0.0, 1.0], 1)
    cube = pc.mesh.extrude(side, [1.0, 0.0, 0.0], 1)
    x0 = pc.mesh.points_on_plane(cube, [0.0, 0.0, 0.0], [1.0, 0.0, 0.0])
    x1 = pc.mesh.points_on_plane(cube, [1.0, 0.0, 0.0], [1.0, 0.0, 0.0])
    z0 = pc.mesh.points_on_plane(cube, [0.0, 0.0, 0.0], [0.0, 0.0, 1.0])
    z1 = pc.mesh.points_on_plane(cube, [0.0, 0.0, 1.0], [0.0, 0.0, 1.0])

    fes = pc.FiniteElementSpace(cube)
    law = pc.model.plasticity_perfect(fes, "full_3d", strain_measure="hencky")
    pull = pc.model.dirichlet(x0, law, "u_x")
    model = (
        law
        | pull
        | pc.model.dirichlet(x1, law, "u_x")
        | pc.model.dirichlet(z0, law, "u_z")
        | pc.model.dirichlet(z1, law, "u_z")
        | pc.model.dirichlet(pc.mesh.poi1_from_nodes([p1]), law, "u_y")
    )
    materials = pc.element_field.material_field(
        model, [("E", E), ("nu", NU), ("sigma_y", SIGMA_Y)]
    )
    unit = pc.NodeField(pull.multiplier_mesh(), ["imposed"]) - 1.0
    data = {
        "model": model,
        "times": TIMES,
        "materials": materials,
        "loads": pc.Evolution(
            [(0.0, unit * 0.0), (20.0, unit * 20.0)], abscissa_type="t"
        ),
        "precision": 1e-9,
    }
    pc.stepping.step_by_step(data)

    # The volume of the deformed cube, at the step the file checks.
    deformed = coords.add_config("deformed")
    pc.coords.displace_from(
        data["results"][CHECKED]["displacement"], coords.active, deformed
    )
    one = pc.NodeField(cube, ["one"]) + 1.0
    with coords.in_config(deformed):
        volume = pc.measure.integral(one, "one", fes)

    # The state at the end, t = 2.
    last = data["results"][-1]
    displacement, state = last["displacement"], last["behaviour"]
    gradient = pc.element_field.deformation(displacement, fes, "gradient")
    cauchy = pc.element_field.stress_measure(state, gradient, "cauchy")
    return {
        "volume_change": volume - 1.0,
        "sxx_end": cauchy.max("sigma_xx") * 1e-6,
        "szz_end": cauchy.max("sigma_zz") * 1e-6,
        "uy_end": displacement.value(p2, "u_y"),
        "p_end": state.max("p"),
    }


if __name__ == "__main__":
    print(main("."))
