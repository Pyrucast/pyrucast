"""vari-youn-4 — bar in tension, Young's modulus function of a computed temperature, QUA4.

Problem: the bar of `vari-youn-2`, 10 m long, of section 1 m², pulled by a force
that grows linearly from 0 to F = 9.9e9 N at t = 1 while its Young's modulus falls
from E0 = 2e11 Pa to a tenth of it. Here the modulus is a law E(T) of the
temperature, and a thermal model computes T in the same run: at each step the heat
problem is solved first, then the mechanics with E at the temperature reached. T is
imposed at every node and grows linearly from 0 to 1.8.

Reference: T(t) = 1.8 t, and in small displacements, with ν = 0 and no thermal
expansion,

    u(t) = F(t) L / (E(t) S),   F(t) = F t,   E(t) = E0 (1 − 0.9 t)

Compared: the temperature and the displacement of the end at t = 0.2, 0.6 and 1, and
the largest gap of the displacement to the formula over the five instants (the
`.dgibi` file's test).

Mesh and times: the `.dgibi` file's — one QUA4, five steps of 0.2.

Running::

    python validation/15_thermo_mechanics/vari-youn-4/run.py
"""

import pyrucast as pc

LENGTH, HEIGHT = 10.0, 1.0  # m, for a thickness of 1 m
NU, ALPHA = 0.0, 0.0
YOUNG = [(-2.0, 4e11), (2.0, 0.0)]  # (T, Pa), linear in between
K, RHO, CP = 1000.0, 1000.0, 1000.0  # W/m/K, kg/m³, J/kg/K
T_END = 1.8  # at t = 1
FORCE = 9.9e9  # N, at t = 1
TIMES = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
SHOWN = (1, 3, 5)  # the steps read


def exact(t: float) -> float:
    """The displacement of the end at time ``t``."""
    young = 2e11 - 1e11 * T_END * t
    return FORCE * t * LENGTH / (young * HEIGHT)


def main(out: str | None = None) -> dict[str, float]:
    coords = pc.Coords(2)
    a = coords.add_node([0.0, 0.0])
    b = coords.add_node([0.0, HEIGHT])
    held = pc.mesh.line(a, b, 1)
    bar = pc.mesh.extrude(held, [LENGTH, 0.0], 1)
    end = bar.nearest_node([LENGTH, 0.0])
    pulled = pc.mesh.line(end, bar.nearest_node([LENGTH, HEIGHT]), 1)
    every_node = pc.mesh.consolidate(pc.mesh.to_poi1(bar))

    fes = pc.FiniteElementSpace(bar)
    conduction = pc.model.heat_conduction(fes)
    elasticity = pc.model.elasticity(fes, "plane_strain")
    heated = pc.model.dirichlet(every_node, conduction, "T")
    model = (
        conduction
        | heated
        | elasticity
        | pc.model.dirichlet(held, elasticity, "u_x")
        | pc.model.dirichlet(pc.mesh.poi1_from_nodes([a]), elasticity, "u_y")
    )
    traction = pc.model.flux(pc.FiniteElementSpace(pulled), elasticity, "f_x")
    density = pc.element_field.material_field(traction, [("phi_f_x", FORCE / HEIGHT)])
    force = pc.node_field.external_forces(traction, density)
    temperature = pc.NodeField(heated.multiplier_mesh(), ["imposed"]) + T_END
    loads = force | temperature

    data = {
        "model": model,
        "times": TIMES,
        # All but the Young's modulus.
        "materials": pc.element_field.material_field(
            model, [("nu", NU), ("alpha", ALPHA), ("k", K), ("rho", RHO), ("cp", CP)]
        ),
        # Read at the temperature the thermal model computes.
        "material_laws": pc.Evolution(
            YOUNG, abscissa_type="T", ordinate_type="E", support=elasticity.fespace()
        ),
        "loads": pc.Evolution([(0.0, loads * 0.0), (1.0, loads)], abscissa_type="t"),
        "initial": {"temperature": pc.NodeField(bar, ["T"])},
    }
    pc.stepping.step_by_step(data)

    records = data["results"]
    computed = [record["displacement"].value(end, "u_x") for record in records]
    values = {
        "gap_max": max(abs(u - exact(t)) for t, u in zip(TIMES, computed, strict=True))
    }
    for i in SHOWN:
        values[f"T_{i}"] = records[i]["temperature"].value(end, "T")
        values[f"u_{i}"] = computed[i]
    return values


if __name__ == "__main__":
    print(main("."))
