"""elas18 — cantilever beam under an end force, Bernoulli.

Problem: a beam 10 m long, of section 0.5 × 1 m, clamped at one end, carries a
force of 50 kN along y at the other end. Reference: P·L³/3EI, without shear.

Mesh: the `.dgibi` file's — 5 beam elements along x.

Running::

    python validation/01_elasticity/elas18/run.py
"""

import pyrucast as pc

HEIGHT, WIDTH, LENGTH = 1.0, 0.5, 10.0  # the height is along y
E, NU, FORCE = 1e10, 0.3, 50000.0
N = 5


def main(out: str | None = None) -> dict[str, float]:
    coords = pc.Coords(3)
    clamped = coords.add_node([0.0, 0.0, 0.0])
    tip = coords.add_node([LENGTH, 0.0, 0.0])
    line = pc.mesh.line(clamped, tip, N)

    beam = pc.model.bernoulli(pc.FiniteElementSpace(line, interpolation="HERMITE3"))
    model = beam
    for variable in beam.primal_vars():
        model = model | pc.model.dirichlet(
            pc.mesh.poi1_from_nodes([clamped]), beam, variable
        )
    i_y, i_z = HEIGHT * WIDTH**3 / 12.0, WIDTH * HEIGHT**3 / 12.0
    materials = pc.element_field.material_field(
        model,
        [
            ("E", E),
            ("G", E / (2.0 * (1.0 + NU))),
            ("A", WIDTH * HEIGHT),
            ("I_y", i_y),
            ("I_z", i_z),
            ("J", i_y + i_z),
        ],
    )
    load = pc.NodeField(pc.mesh.poi1_from_nodes([tip]), ["f_y"])
    load[0].set_value(tip, "f_y", FORCE)
    u = pc.solver.solve(pc.matrix.stiffness(model, materials), load)
    return {"uy_tip": u.value(tip, "u_y")}


if __name__ == "__main__":
    print(main("."))
