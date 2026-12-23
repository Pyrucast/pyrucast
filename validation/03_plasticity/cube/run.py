"""cube — a cube strained in one direction, perfect plasticity (NAFEMS).

Problem: a unit cube (E = 2.5e11 Pa, ν = 0.25, σ_y = 5e6 Pa) is strained along
x with its lateral strains held at zero: ε_xx = 2.5e-5 per unit time, up to 5e-5
at t = 2, then back to 0 at t = 4. Reference (Hinton and Ezatt, NAFEMS): the
stresses at each of the four times, analytical — elastic at t = 1, yielding
during the second step, elastic during the third, yielding the other way during
the fourth.

Mesh: the `.dgibi` file's — two HEX8 along x.

Running::

    python validation/03_plasticity/cube/run.py
"""

import pyrucast as pc

E, NU, SIGMA_Y = 2.5e11, 0.25, 5e6
STRAIN = 2.5e-5  # per unit time
TIMES = [0.0, 1.0, 2.0, 3.0, 4.0]
AMPLITUDES = [0.0, 1.0, 2.0, 1.0, 0.0]


def main(out: str | None = None) -> dict[str, float]:
    coords = pc.Coords(3)
    a = coords.add_node([0.0, 0.0, 0.0])
    b = coords.add_node([0.0, 1.0, 0.0])
    face = pc.mesh.extrude(pc.mesh.line(a, b, 1), [0.0, 0.0, 1.0], 1)
    cube = pc.mesh.extrude(face, [1.0, 0.0, 0.0], 2)
    every_node = pc.mesh.consolidate(pc.mesh.to_poi1(cube))

    plasticity = pc.model.plasticity_perfect(pc.FiniteElementSpace(cube), "full_3d")

    def hold(x):
        section = pc.mesh.points_on_plane(cube, [x, 0.0, 0.0], [1.0, 0.0, 0.0])
        return pc.model.dirichlet(section, plasticity, "u_x")

    middle, end = hold(0.5), hold(1.0)
    model = (
        plasticity
        | hold(0.0)
        | middle
        | end
        | pc.model.dirichlet(every_node, plasticity, "u_y")
        | pc.model.dirichlet(every_node, plasticity, "u_z")
    )
    materials = pc.element_field.material_field(
        model, [("E", E), ("nu", NU), ("sigma_y", SIGMA_Y)]
    )
    unit = (pc.NodeField(middle.multiplier_mesh(), ["imposed"]) + 0.5 * STRAIN) | (
        pc.NodeField(end.multiplier_mesh(), ["imposed"]) + STRAIN
    )
    data = {
        "model": model,
        "times": TIMES,
        "materials": materials,
        "loads": pc.Evolution(
            [(t, unit * a) for t, a in zip(TIMES, AMPLITUDES, strict=True)],
            abscissa_type="t",
        ),
    }
    pc.stepping.step_by_step(data)

    values = {}
    for i, record in enumerate(data["results"][1:], start=1):
        for axis in ("xx", "yy", "zz"):
            stress = record["behaviour"][0].value(0, 0, f"sigma_{axis}")
            values[f"s{axis}_{i}"] = stress * 1e-6
    return values


if __name__ == "__main__":
    print(main("."))
