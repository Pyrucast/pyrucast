"""ther8 — a plate cooled by convection on two sides (NAFEMS T4).

Problem: a plate 0.6 × 1.0 m (k = 52 W/m/K) has its lower side held at 100 °C,
its left side insulated, and exchanges with a medium at 0 °C on its right and
upper sides (h = 750 W/m²/K). Reference: the temperature at E (0.6, 0.2),
18.3 °C.

Mesh: the `.dgibi` file's — 3 × 5 QUA8.

Running::

    python validation/14_thermal/ther8/run.py
"""

import os

import pyrucast as pc

WIDTH, HEIGHT = 0.6, 1.0
K, H, T_LOW, T_EXT = 52.0, 750.0, 100.0, 0.0


def main(out: str | None = None) -> dict[str, float]:
    coords = pc.Coords(2)
    pa = coords.add_node([0.0, 0.0])
    pb = coords.add_node([WIDTH, 0.0])
    pc_ = coords.add_node([WIDTH, HEIGHT])
    pd = coords.add_node([0.0, HEIGHT])
    ab = pc.mesh.line(pa, pb, 3, "SEG3")
    bc = pc.mesh.line(pb, pc_, 5, "SEG3")
    cd = pc.mesh.line(pc_, pd, 3, "SEG3")
    da = pc.mesh.line(pd, pa, 5, "SEG3")
    plate = pc.mesh.transfinite(ab, bc, cd, da)
    pe = plate.nearest_node([WIDTH, 0.2])

    conduction = pc.model.heat_conduction(pc.FiniteElementSpace(plate))
    held = pc.model.dirichlet(pc.mesh.consolidate(ab.to_poi1()), conduction, "T")
    cooled = pc.FiniteElementSpace(bc | cd)
    model = conduction | held | pc.model.boundary_transfer(cooled, conduction, ["T"])
    materials = pc.element_field.material_field(
        model, [("k", K), ("h_T", H), ("a_ext_T", T_EXT)]
    )
    imposed = pc.NodeField(held.multiplier_mesh(), ["imposed"]) + T_LOW
    rhs = pc.node_field.external_forces(model, materials) | imposed
    temperature = pc.solver.solve(pc.matrix.stiffness(model, materials), rhs)

    if out:
        plate.plot(
            title="ther8 — T (°C)",
            field=temperature,
            component="T",
            cmap="viridis",
            save=os.path.join(out, "T.svg"),
        )
    return {"T_E": temperature.value(pe, "T")}


if __name__ == "__main__":
    print(main("."))
