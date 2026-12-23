"""orth6 — clamped orthotropic square plate, plane stress, QUA4 (VPCS SSLS33/90).

Problem: a square plate of side 1, centred at the origin, of an orthotropic
material whose first axis makes 30° with x, is clamped on its side x = −0.5
and pulled along x by a total force of 1e6 N spread evenly over its side
x = 0.5. References: the displacements of the corners A (0.5, 0.5),
D (0.5, −0.5) and of the centre E, and the stress sigma_xx at E.
It is the plate of `stru2`, with other references and a tighter criterion.

Mesh: 10 × 10 QUA4, the `.dgibi` file's (a regular grid). The force spread evenly is
a uniform line load of 1e6 N/m, whose consistent nodal forces are the `.dgibi` file's.

Running::

    python validation/01_elasticity/orth6/run.py
"""

import math
import os

import pyrucast as pc

E1, E2, E3 = 2.5737e10, 7.377e9, 7.377e9  # Pa
NU12, NU23, NU13 = 0.31, 0.31, 0.31
G12 = 2.319e9  # Pa; G_13 and G_23 play no part in plane stress
ANGLE = 30.0  # first material axis, from x, degrees
FORCE = 1e6  # total force along x on the side x = 0.5, N
N = 10  # elements per side


def main(out: str | None = None) -> dict[str, float]:
    coords = pc.Coords(2)
    pa = coords.add_node([0.5, 0.5])
    pb = coords.add_node([-0.5, 0.5])
    pc_ = coords.add_node([-0.5, -0.5])
    pd = coords.add_node([0.5, -0.5])
    clamped_side = pc.mesh.line(pb, pc_, N)
    loaded_side = pc.mesh.line(pd, pa, N)
    plate = pc.mesh.transfinite(
        pc.mesh.line(pa, pb, N), clamped_side, pc.mesh.line(pc_, pd, N), loaded_side
    )
    pe = plate.nearest_node([0.0, 0.0])

    elasticity = pc.model.elasticity(
        pc.FiniteElementSpace(plate), "plane_stress", symmetry="orthotropic"
    )
    clamped = pc.mesh.consolidate(clamped_side.to_poi1())
    model = (
        elasticity
        | pc.model.dirichlet(clamped, elasticity, "u_x")
        | pc.model.dirichlet(clamped, elasticity, "u_y")
        | pc.model.flux(pc.FiniteElementSpace(loaded_side), elasticity, "f_x")
    )
    a = math.radians(ANGLE)
    materials = pc.element_field.material_field(
        model,
        [
            ("E_1", E1),
            ("E_2", E2),
            ("E_3", E3),
            ("nu_12", NU12),
            ("nu_13", NU13),
            ("nu_23", NU23),
            ("G_12", G12),
            ("G_13", G12),
            ("G_23", G12),
            ("V1X", math.cos(a)),
            ("V1Y", math.sin(a)),
            ("phi_f_x", FORCE / 1.0),  # per unit length of the side
        ],
    )
    forces = pc.node_field.external_forces(model, materials)
    u = pc.solver.solve(pc.matrix.stiffness(model, materials), forces)
    strain = pc.element_field.strain(elasticity, u, materials)
    stress = pc.node_field.to_nodes(
        pc.element_field.elastic_stress(elasticity, strain, materials)
    )

    if out:
        plate.plot(
            title="orth6 — sigma_xx (Pa)",
            field=stress,
            component="sigma_xx",
            cmap="viridis",
            save=os.path.join(out, "sigma_xx.svg"),
        )
    scale = 1e-4  # the references' unit
    return {
        "ux_A": u.value(pa, "u_x") / scale,
        "uy_A": u.value(pa, "u_y") / scale,
        "ux_D": u.value(pd, "u_x") / scale,
        "uy_D": u.value(pd, "u_y") / scale,
        "ux_E": u.value(pe, "u_x") / scale,
        "uy_E": u.value(pe, "u_y") / scale,
        "sigma_xx_E": stress.value(pe, "sigma_xx") / 1e6,
        "sigma_yy_E": stress.value(pe, "sigma_yy") / 1e6,
        "sigma_xy_E": stress.value(pe, "sigma_xy") / 1e6,
    }


if __name__ == "__main__":
    print(main("."))
