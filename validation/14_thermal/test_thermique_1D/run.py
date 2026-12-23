"""test_thermique_1D — a 1-D bar heated by a uniform source, held at both ends.

Problem: a bar of length 1 (k = 130) held at 0 at both ends carries a source
of 25 per unit length. Reference: T = f·x·(1 − x)/2k, exact at the nodes of
linear elements. The temperature is also read at x = 0.5, inside an element:
there the linear interpolation gives 2.30769e-2 for an exact 2.4038e-2.

Mesh: the `.dgibi` file's — 5 SEG2 in 1-D.

Running::

    python validation/14_thermal/test_thermique_1D/run.py
"""

import math

import pyrucast as pc

K, SOURCE = 130.0, 25.0
N = 5


def main(out: str | None = None) -> dict[str, float]:
    coords = pc.Coords(1)
    p0 = coords.add_node([0.0])
    p1 = coords.add_node([1.0])
    bar = pc.mesh.line(p0, p1, N)
    ends = pc.mesh.poi1_from_nodes([p0, p1])

    fes = pc.FiniteElementSpace(bar)
    conduction = pc.model.heat_conduction(fes)
    model = (
        conduction
        | pc.model.dirichlet(ends, conduction, "T")
        | pc.model.flux(fes, conduction, "q")
    )
    materials = pc.element_field.material_field(model, [("k", K), ("phi_q", SOURCE)])
    rhs = pc.node_field.external_forces(model, materials)
    temperature = pc.solver.solve(pc.matrix.stiffness(model, materials), rhs)

    square = 0.0
    for i in range(N + 1):
        x = i / N
        exact = SOURCE * x * (1.0 - x) / (2.0 * K)
        square += (temperature.value(bar.nearest_node([x]), "T") - exact) ** 2

    middle = coords.add_node([0.5])
    read = pc.node_field.project(
        pc.element_field.interp_to_gauss(temperature, fes),
        bar,
        pc.mesh.poi1_from_nodes([middle]),
    )
    return {"error": math.sqrt(square / N), "T_middle": read.value(middle, "T")}


if __name__ == "__main__":
    print(main("."))
