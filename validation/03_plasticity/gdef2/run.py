"""gdef2 — simple shear of an elastic-plastic square, up to a shear of 5.

Problem: the lower side of a unit square is held and its upper side slides along
x by γ = t, without moving along y, in 50 steps up to γ = 5. The material is
elastic (E = 1000, ν = 0.3), then plastic with the yield stress 1 + 3 p, where p
is the accumulated plastic strain.
Reference: with the elastic strains left out, the plastic flow of a von Mises
material in simple shear is p = γ/√3, and σ_xy = (1 + 3 p)/√3 = 1/√3 + γ.

The law reads the Hencky strain ½ ln C and subtracts the plastic strain from it.

Mesh: the `.dgibi` file's — one QUA4, every displacement imposed.

Running::

    python validation/03_plasticity/gdef2/run.py
"""

import math
import os

import pyrucast as pc

E, NU, SIGMA_Y, H = 1000.0, 0.3, 1.0, 3.0
STEP, STEPS = 0.1, 50
READ_AT = {10: 1, 20: 2, 30: 3, 50: 5}  # step number: value of γ


def main(out: str | None = None) -> dict[str, float]:
    coords = pc.Coords(2)
    p1 = coords.add_node([0.0, 0.0])
    p2 = coords.add_node([1.0, 0.0])
    lower = pc.mesh.line(p1, p2, 1)
    square = pc.mesh.extrude(lower, [0.0, 1.0], 1)
    upper = pc.mesh.points_on_line(square, [0.0, 1.0], [1.0, 1.0])

    fes = pc.FiniteElementSpace(square)
    law = pc.model.plasticity_isotropic(fes, "plane_strain", strain_measure="hencky")
    slide = pc.model.dirichlet(upper, law, "u_x")
    model = (
        law
        | slide
        | pc.model.dirichlet(upper, law, "u_y")
        | pc.model.dirichlet(lower, law, "u_x")
        | pc.model.dirichlet(lower, law, "u_y")
    )
    unit = pc.NodeField(slide.multiplier_mesh(), ["imposed"]) + 1.0
    data = {
        "model": model,
        "times": [STEP * i for i in range(STEPS + 1)],
        "materials": pc.element_field.material_field(
            model, [("E", E), ("nu", NU), ("sigma_y", SIGMA_Y), ("H", H)]
        ),
        "loads": pc.Evolution(
            [(0.0, unit * 0.0), (10.0, unit * 10.0)], abscissa_type="t"
        ),
    }
    pc.stepping.step_by_step(data)

    shears, stresses = [], []
    for record in data["results"][1:]:
        displacement = record["displacement"]
        gradient = pc.element_field.deformation(displacement, fes, "gradient")
        stress = pc.element_field.stress_measure(
            record["behaviour"], gradient, "cauchy"
        )
        shears.append(displacement.max("u_x"))
        stresses.append(stress.unit().value(0, 0, "sigma_xy"))

    exact = [1.0 / math.sqrt(3.0) + shear for shear in shears]
    gap = max(abs(a - b) for a, b in zip(stresses, exact, strict=True))
    values = {"err_xy": gap / max(exact)}
    for step, name in READ_AT.items():
        values[f"sxy_{name}"] = stresses[step - 1]
    values["p_5"] = data["results"][-1]["behaviour"].max("p")

    if out:
        curves = pc.SubEvolution(list(zip(shears, stresses, strict=True)))
        curves = curves | pc.SubEvolution(list(zip(shears, exact, strict=True)))
        curves.plot(
            x_label="shear γ",
            y_label="σ_xy",
            title="gdef2 — pyrucast (zone 0) and reference 1/√3 + γ (zone 1)",
            save=os.path.join(out, "shear_stress.svg"),
        )
    return values


if __name__ == "__main__":
    print(main("."))
