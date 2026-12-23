"""ther1bis — a wall heated by a volume source in its upper third.

Problem: a wall 3 × 6 m (k = 100 W/m/K) has its lower side held at 10 °C, its
other sides insulated, and a source of 1000 W/m³ in its upper third.
Reference: the temperature of the upper side, analytical.

Mesh: the `.dgibi` file's — 50 QUA4 across, 100 in the lower part and 50 in the
heated part.

Running::

    python validation/14_thermal/ther1bis/run.py
"""

import pyrucast as pc

K, T_LOW, SOURCE = 100.0, 10.0, 1000.0
WIDTH, H_COLD, H_HEATED = 3.0, 4.0, 2.0


def main(out: str | None = None) -> dict[str, float]:
    coords = pc.Coords(2)
    a1 = coords.add_node([0.0, 0.0])
    a2 = coords.add_node([WIDTH, 0.0])
    b1 = coords.add_node([0.0, H_COLD])
    b2 = coords.add_node([WIDTH, H_COLD])
    c1 = coords.add_node([0.0, H_COLD + H_HEATED])
    c2 = coords.add_node([WIDTH, H_COLD + H_HEATED])
    bottom, middle, top = (
        pc.mesh.line(p, q, 50) for p, q in ((a1, a2), (b1, b2), (c1, c2))
    )
    wall = pc.mesh.sweep(bottom, middle, 100) | pc.mesh.sweep(middle, top, 50)

    fes = pc.FiniteElementSpace(wall)
    conduction = pc.model.heat_conduction(fes)
    held = pc.model.dirichlet(pc.mesh.to_poi1(bottom), conduction, "T")
    model = conduction | held | pc.model.flux(fes[1:2], conduction, "q")
    materials = pc.element_field.material_field(model, [("k", K), ("phi_q", SOURCE)])
    imposed = pc.NodeField(held.multiplier_mesh(), ["imposed"]) + T_LOW
    rhs = pc.node_field.external_forces(model, materials) | imposed
    temperature = pc.solver.solve(pc.matrix.stiffness(model, materials), rhs)

    return {"T_C2": temperature.value(c2, "T")}


if __name__ == "__main__":
    print(main("."))
