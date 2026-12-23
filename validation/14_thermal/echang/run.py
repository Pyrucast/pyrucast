"""echang — three facing plates exchanging heat by convection.

Problem: three parallel plates of 1 × 1 m, 1 mm thick and 0.1 m apart, exchange
heat face to face (200 W/m²/K between neighbours). The lower one is held at
1000 K, the upper one at 2000 K. Reference: the temperature of the middle
plate, 1500 K.

Mesh: one layer of 3 × 3 HEX8 per plate. The `.dgibi` file's surfaces are meshed
freely from the same contour of 3 cells per side.

Running::

    python validation/14_thermal/echang/run.py
"""

import pyrucast as pc

T_LOW, T_HIGH = 1000.0, 2000.0
H, K = 200.0, 2e3
GAP, THICKNESS = 0.1, 1e-3
N = 3


def main(out: str | None = None) -> dict[str, float]:
    coords = pc.Coords(3)
    a = coords.add_node([0.0, 0.0, 0.0])
    b = coords.add_node([1.0, 0.0, 0.0])
    base = pc.mesh.extrude(pc.mesh.line(a, b, N), [0.0, 1.0, 0.0], N)

    plates, lower_faces, upper_faces = [], [], []
    for i in range(3):
        lower = pc.mesh.translate(base, [0.0, 0.0, i * (THICKNESS + GAP)])
        upper = pc.mesh.translate(lower, [0.0, 0.0, THICKNESS])
        lower_faces.append(lower)
        upper_faces.append(upper)
        plates.append(pc.mesh.sweep(lower, upper, 1))
    low, middle, high = plates

    conduction = pc.model.heat_conduction(pc.FiniteElementSpace(low | middle | high))

    def exchange(face, facing):
        return pc.model.interface_transfer(
            pc.FiniteElementSpace(face),
            pc.FiniteElementSpace(facing),
            conduction,
            ["T"],
            tol=1.5 * GAP,
        )

    held_low = pc.model.dirichlet(
        pc.mesh.consolidate(pc.mesh.to_poi1(low)), conduction, "T"
    )
    held_high = pc.model.dirichlet(
        pc.mesh.consolidate(pc.mesh.to_poi1(high)), conduction, "T"
    )
    model = (
        conduction
        | exchange(upper_faces[0], lower_faces[1])
        | exchange(upper_faces[1], lower_faces[2])
        | held_low
        | held_high
    )
    materials = pc.element_field.material_field(model, [("k", K), ("h_T", H)])
    imposed = (pc.NodeField(held_low.multiplier_mesh(), ["imposed"]) + T_LOW) | (
        pc.NodeField(held_high.multiplier_mesh(), ["imposed"]) + T_HIGH
    )
    temperature = pc.solver.solve(pc.matrix.stiffness(model, materials), imposed)
    in_middle = pc.node_field.restrict(
        temperature, pc.mesh.consolidate(pc.mesh.to_poi1(middle))
    )
    return {"T_2": in_middle.sum("T") / in_middle.node_count}


if __name__ == "__main__":
    print(main("."))
