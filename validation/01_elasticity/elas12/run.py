"""elas12 — thin half-circular arch, pinned at one end and on a roller at the other.

Problem: a half-circular arch of radius 1 m, of tubular section, is pinned at
A (−1, 0) and rests on a roller at B (1, 0); a vertical force of 100 N acts
at its top C (0, 1). Reference (V.P.C.S. SSLL08/90, P. Dellus): the rotations
at A and B, the vertical displacement of C and the horizontal one of B.

Mesh: the `.dgibi` file's — 6 beam elements on each quarter of circle.

Running::

    python validation/01_elasticity/elas12/run.py
"""

import pyrucast as pc

E, NU = 2e11, 0.3
SECTION, INERTIA, TORSION = 1.131e-4, 4.637e-9, 1000.0
FORCE = -100.0  # N, along y at C
N = 6  # elements per quarter of circle


def main(out: str | None = None) -> dict[str, float]:
    coords = pc.Coords(3)
    centre = coords.add_node([0.0, 0.0, 0.0])
    pa = coords.add_node([-1.0, 0.0, 0.0])
    pb = coords.add_node([1.0, 0.0, 0.0])
    pc_ = coords.add_node([0.0, 1.0, 0.0])
    arch = pc.mesh.arc(pa, centre, pc_, N) | pc.mesh.arc(pc_, centre, pb, N)
    every_node = pc.mesh.consolidate(pc.mesh.to_poi1(arch))

    beam = pc.model.bernoulli(pc.FiniteElementSpace(arch, interpolation="HERMITE3"))
    model = (
        beam
        | pc.model.dirichlet(pc.mesh.poi1_from_nodes([pa]), beam, "u_x")
        | pc.model.dirichlet(pc.mesh.poi1_from_nodes([pa, pb]), beam, "u_y")
        | pc.model.dirichlet(every_node, beam, "u_z")
        | pc.model.dirichlet(every_node, beam, "r_x")
    )
    materials = pc.element_field.material_field(
        model,
        [
            ("E", E),
            ("G", E / (2.0 * (1.0 + NU))),
            ("A", SECTION),
            ("I_y", INERTIA),
            ("I_z", INERTIA),
            ("J", TORSION),
        ],
    )
    load = pc.NodeField(pc.mesh.poi1_from_nodes([pc_]), ["f_y"])
    load[0].set_value(pc_, "f_y", FORCE)
    u = pc.solver.solve(pc.matrix.stiffness(model, materials), load)
    return {
        "rz_A": u.value(pa, "r_z"),
        "rz_B": u.value(pb, "r_z"),
        "uy_C": u.value(pc_, "u_y"),
        "ux_B": u.value(pb, "u_x"),
    }


if __name__ == "__main__":
    print(main("."))
