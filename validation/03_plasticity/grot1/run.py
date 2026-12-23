"""grot1 — one element turned by 90°, then stretched, in large displacements.

Problem: a square of side 1000 in plane strain (E = 200 000, ν = 0.3, perfect
plasticity with a yield stress of 1e7 that is never reached) has the
displacements of its four nodes imposed. The first step turns it by 90° about
its lower left corner; the second one stretches it by 100 along y, that is by
10 %, in the turned position. References: no stress after the rotation, and the
reaction at p2 along y after the stretch, given by the `.dgibi` file.

The law reads the Hencky strain ½ ln C, which a rotation leaves at zero. The
deformation is uniform and every node is imposed: the result is the law's own
answer to a stretch of 1.1.

Mesh: the `.dgibi` file's — one QUA4.

Running::

    python validation/03_plasticity/grot1/run.py
"""

import pyrucast as pc

E, NU, SIGMA_Y = 200_000.0, 0.3, 1e7  # MPa
SIDE = 1000.0  # mm
STRETCH = 100.0  # mm
TIMES = [0.0, 19.0, 20.0]


def main(out: str | None = None) -> dict[str, float]:
    coords = pc.Coords(2)
    p3 = coords.add_node([0.0, 0.0])
    p1 = coords.add_node([0.0, SIDE])
    square = pc.mesh.extrude(pc.mesh.line(p3, p1, 1), [SIDE, 0.0], 1)
    p2 = square.nearest_node([SIDE, SIDE])
    p4 = square.nearest_node([SIDE, 0.0])
    corners = pc.mesh.poi1_from_nodes([p1, p2, p3, p4])

    fes = pc.FiniteElementSpace(square)
    plasticity = pc.model.plasticity_perfect(
        fes, "plane_strain", strain_measure="hencky"
    )
    hold_x = pc.model.dirichlet(corners, plasticity, "u_x")
    hold_y = pc.model.dirichlet(corners, plasticity, "u_y")
    model = plasticity | hold_x | hold_y
    materials = pc.element_field.material_field(
        model, [("E", E), ("nu", NU), ("sigma_y", SIGMA_Y)]
    )

    # Turned by 90° about p3, a point (x, y) moves to (−y, x).
    turned_x = hold_x.constraint_rhs([(p1, -SIDE), (p2, -2.0 * SIDE), (p4, -SIDE)])
    turned_y = hold_y.constraint_rhs([(p1, -SIDE), (p4, SIDE)])
    stretched_y = hold_y.constraint_rhs(
        [(p1, -SIDE), (p2, STRETCH), (p4, SIDE + STRETCH)]
    )
    turned = turned_x | turned_y
    stretched = turned_x | stretched_y
    data = {
        "model": model,
        "times": TIMES,
        "materials": materials,
        "loads": pc.Evolution(
            list(zip(TIMES, [turned * 0.0, turned, stretched], strict=True)),
            abscissa_type="t",
        ),
    }
    pc.stepping.step_by_step(data)
    _, rotation, stretch = data["results"]

    def cauchy(record):
        gradient = pc.element_field.deformation(record["displacement"], fes, "gradient")
        return pc.element_field.stress_measure(record["behaviour"], gradient, "cauchy")

    stress = cauchy(stretch)
    return {
        "stress_turned": cauchy(rotation).abs().max(),
        "fy_p2": stretch["reactions"].value(p2, "f_y"),
        "syy": stress.max("sigma_yy"),
        "sxx": stress.max("sigma_xx"),
    }


if __name__ == "__main__":
    print(main("."))
