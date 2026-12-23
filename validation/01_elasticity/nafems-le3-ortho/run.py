"""nafems-le3-ortho — pinched hemisphere (NAFEMS LE3), orthotropic shell.

Problem: a hemisphere of radius 10 m and thickness 0.04 m, free at its edge, is
pulled along x and pushed along y by opposite unit forces at the ends of two
diameters of the edge. The
material is given as orthotropic, with the constants of an isotropic one and an
oblique fibre: the result must be the isotropic one's. A quarter is meshed. Reference (NAFEMS LE3): the
displacement of each loaded point along its force, 0.0925 m, as
in the isotropic case.

Mesh: the `.dgibi` file's — three patches of 2 × 2 QUA4 bounded by great circles,
their middle nodes pushed onto the sphere.

Running::

    python validation/01_elasticity/nafems-le3-ortho/run.py
"""

import math
import os

import pyrucast as pc

RADIUS, THICKNESS = 10.0, 0.04
E, NU = 6.825e7, 0.3
G = E / (2.0 * (1.0 + NU))
FIBRE = (1.0, -1.0, 1.0)  # projected on each element
FORCE = 1.0
N = 2  # elements per side of each patch
TOL = 1e-6


def main(out: str | None = None) -> dict[str, float]:
    coords = pc.Coords(3)
    r2, r3 = RADIUS / math.sqrt(2.0), RADIUS / math.sqrt(3.0)
    centre = coords.add_node([0.0, 0.0, 0.0])
    px = coords.add_node([RADIUS, 0.0, 0.0])
    py = coords.add_node([0.0, RADIUS, 0.0])
    pz = coords.add_node([0.0, 0.0, RADIUS])
    pxy = coords.add_node([r2, r2, 0.0])
    pxz = coords.add_node([r2, 0.0, r2])
    pyz = coords.add_node([0.0, r2, r2])
    pxyz = coords.add_node([r3, r3, r3])

    def patch(a, b, c, d):
        sides = [
            pc.mesh.arc(p, centre, q, N) for p, q in ((a, b), (b, c), (c, d), (d, a))
        ]
        return pc.mesh.transfinite(*sides)

    patches = (
        patch(px, pxy, pxyz, pxz)
        | patch(py, pyz, pxyz, pxy)
        | patch(pz, pxz, pxyz, pyz)
    )
    shell_mesh = pc.mesh.merge_nodes(
        pc.mesh.project_on_sphere(patches, [0.0, 0.0, 0.0], RADIUS), TOL
    )
    at_x = shell_mesh.nearest_node([RADIUS, 0.0, 0.0])
    at_y = shell_mesh.nearest_node([0.0, RADIUS, 0.0])
    top = shell_mesh.nearest_node([0.0, 0.0, RADIUS])
    plane_y0 = pc.mesh.points_on_plane(shell_mesh, [0.0, 0.0, 0.0], [0.0, 1.0, 0.0])
    plane_x0 = pc.mesh.points_on_plane(shell_mesh, [0.0, 0.0, 0.0], [1.0, 0.0, 0.0])

    shell = pc.model.shell(
        pc.FiniteElementSpace(shell_mesh), "thick", symmetry="orthotropic"
    )
    blocked = {
        "u_x": plane_x0,
        "u_y": plane_y0,
        "u_z": pc.mesh.poi1_from_nodes([top]),
        "r_x": plane_y0,
        "r_y": plane_x0,
        "r_z": pc.mesh.consolidate(plane_x0 | plane_y0),
    }
    model = shell
    for variable, nodes in blocked.items():
        model = model | pc.model.dirichlet(nodes, shell, variable)
    materials = pc.element_field.material_field(
        model,
        [
            ("E_1", E),
            ("E_2", E),
            ("nu_12", NU),
            ("G_12", G),
            ("G_13", G),
            ("G_23", G),
            ("V1X", FIBRE[0]),
            ("V1Y", FIBRE[1]),
            ("V1Z", FIBRE[2]),
            ("h", THICKNESS),
        ],
    )
    load = pc.NodeField(pc.mesh.poi1_from_nodes([at_x, at_y]), ["f_x", "f_y"])
    load[0].set_value(at_x, "f_x", FORCE)
    load[0].set_value(at_y, "f_y", -FORCE)
    u = pc.solver.solve(pc.matrix.stiffness(model, materials), load)

    if out:
        shell_mesh.plot(
            title="nafems-le3-ortho — u_x (m)",
            field=u,
            component="u_x",
            cmap="viridis",
            save=os.path.join(out, "u_x.svg"),
        )
    return {"ux_x": u.value(at_x, "u_x"), "uy_y": -u.value(at_y, "u_y")}


if __name__ == "__main__":
    print(main("."))
