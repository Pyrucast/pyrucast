"""gdep5 — tension of a bar up to 20 % of elongation, in large strains.

Problem: a bar of section 1 × 1 and length 3, elastic then plastic with an
isotropic hardening, is pulled along z by the displacement 3·t imposed on its
end, up to t = 0.2; its sides are free. The material is given by its
conventional tension curve (force / initial area against elongation), from which
come its true curve (stress against logarithmic strain) and its hardening curve.
Reference: the computed true stress - strain curve must be the given one.

The law reads the Hencky strain ½ ln C, whose axial component is the
logarithmic strain ln(1 + ΔL/L) of the tension curve. The hardening curve of
the file has two points: it is the linear hardening of `plasticity_isotropic`.

Mesh: the `.dgibi` file's — three HEX8 along z.

Running::

    python validation/03_plasticity/gdep5/run.py
"""

import math
import os

import pyrucast as pc

LENGTH = 3.0
NU = 0.3
# The conventional curve: elongation ΔL/L and force / initial area (Pa).
YOUNG = 210e9
ELONGATION = [0.0, 2e-3, 0.2]
NOMINAL = [0.0, YOUNG * 2e-3, YOUNG * 2e-3 + (0.2 - 2e-3) * 1e9]
# The true curve: logarithmic strain and force / current area (Pa).
STRAIN = [math.log(1.0 + e) for e in ELONGATION]
STRESS = [s * (1.0 + e) for s, e in zip(NOMINAL, ELONGATION, strict=True)]
# The material: Young's modulus is the first slope of the true curve.
E = STRESS[1] / STRAIN[1]
SIGMA_Y = STRESS[1]
H = (STRESS[2] - STRESS[1]) / (STRAIN[2] - STRESS[2] / YOUNG)

RATE = 3.0  # imposed displacement per unit time
TIMES = [2e-3 * i for i in range(101)]
READ_AT = {25: "szz_005", 50: "szz_010", 100: "szz_020"}  # step -> quantity


def area(xs, ys):
    """The area under a curve given by its points."""
    return sum(
        0.5 * (ys[i] + ys[i + 1]) * (xs[i + 1] - xs[i]) for i in range(len(xs) - 1)
    )


def main(out: str | None = None) -> dict[str, float]:
    coords = pc.Coords(3)
    p1 = coords.add_node([0.0, 0.0, 0.0])
    p2 = coords.add_node([1.0, 0.0, 0.0])
    bottom = pc.mesh.extrude(pc.mesh.line(p1, p2, 1), [0.0, 1.0, 0.0], 1)
    bar = pc.mesh.extrude(bottom, [0.0, 0.0, LENGTH], 3)
    start = pc.mesh.points_on_plane(bar, [0.0, 0.0, 0.0], [0.0, 0.0, 1.0])
    end = pc.mesh.points_on_plane(bar, [0.0, 0.0, LENGTH], [0.0, 0.0, 1.0])

    fes = pc.FiniteElementSpace(bar)
    law = pc.model.plasticity_isotropic(fes, "full_3d", strain_measure="hencky")
    pull = pc.model.dirichlet(end, law, "u_z")
    model = (
        law
        | pull
        | pc.model.dirichlet(start, law, "u_z")
        | pc.model.dirichlet(pc.mesh.poi1_from_nodes([p1]), law, "u_x")
        | pc.model.dirichlet(pc.mesh.poi1_from_nodes([p1, p2]), law, "u_y")
    )
    materials = pc.element_field.material_field(
        model, [("E", E), ("nu", NU), ("sigma_y", SIGMA_Y), ("H", H)]
    )
    unit = pc.NodeField(pull.multiplier_mesh(), ["imposed"]) + RATE
    data = {
        "model": model,
        "times": TIMES,
        "materials": materials,
        "loads": pc.Evolution([(0.0, unit * 0.0), (1.0, unit)], abscissa_type="t"),
    }
    pc.stepping.step_by_step(data)

    # The computed curve: true stress against elastic + plastic strain.
    values = {}
    strains, stresses = [0.0], [0.0]
    for i, record in enumerate(data["results"][1:], start=1):
        state = record["behaviour"]
        gradient = pc.element_field.deformation(record["displacement"], fes, "gradient")
        cauchy = pc.element_field.stress_measure(state, gradient, "cauchy")
        axial = cauchy.max("sigma_zz")
        strains.append(state.max("p") + axial / E)
        stresses.append(pc.element_field.von_mises(law, cauchy).max())
        if i in READ_AT:
            values[READ_AT[i]] = axial * 1e-6

    given = pc.SubEvolution(
        list(zip(STRAIN, STRESS, strict=True)), out_of_range="clamp"
    )
    expected = [given.interpolate_scalar(strain) for strain in strains]
    gaps = [a - b for a, b in zip(stresses, expected, strict=True)]
    values["err1"] = max(abs(gap) for gap in gaps) / max(expected)
    values["err2"] = abs(area(strains, gaps)) / area(STRAIN, STRESS)
    values["strain_end"] = strains[-1]
    reactions = data["results"][-1]["reactions"]
    force = sum(
        reactions.value(end.node(0, k, 0), "f_z") for k in range(end.cell_count)
    )
    values["force_end"] = force * 1e-6

    if out:
        # The yield point, then one computed point out of five.
        shown = [0, 1, *range(5, len(TIMES), 5)]
        curves = pc.Evolution.empty()
        for xs, ys in (
            ([strains[i] for i in shown], [stresses[i] for i in shown]),
            (STRAIN, STRESS),
        ):
            points = [(x, y * 1e-6) for x, y in zip(xs, ys, strict=True)]
            curves = curves | pc.SubEvolution(points)
        curves.plot(
            x_label="logarithmic strain",
            y_label="true stress (MPa)",
            title="gdep5 — computed curve (zone 0) and given curve (zone 1)",
            save=os.path.join(out, "curves.svg"),
        )
    return values


if __name__ == "__main__":
    print(main("."))
