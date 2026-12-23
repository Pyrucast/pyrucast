"""elas10 — thick cylinder / cone / sphere under a temperature gradient (NAFEMS LE11), 3-D.

Problem: a thick vessel, spherical at its base, then conical, then cylindrical,
undergoes the temperature T = r + z (°C). The faces z = 0 and z = 1.79 keep
their level. A quarter of the solid is meshed. Reference: the axial stress at
A (1, 0, 0), −105 MPa.

Mesh: the `.dgibi` file's — the section of elas11 in 40 QUA8, turned by 90° about z in
6 layers of HEX20.

Running::

    python validation/01_elasticity/elas10/run.py
"""

import math
import os

import pyrucast as pc

E, NU, ALPHA = 210e9, 0.3, 2.3e-4  # Pa, —, /°C
T_REF = 0.0  # °C
COS30, SIN30 = math.cos(math.radians(30.0)), math.sin(math.radians(30.0))
COS45 = math.cos(math.radians(45.0))
N_TURN = 6  # layers over the 90° of revolution


def main(out: str | None = None) -> dict[str, float]:
    coords = pc.Coords(3)
    origin = coords.add_node([0.0, 0.0, 0.0])
    pa = coords.add_node([1.0, 0.0, 0.0])
    pb = coords.add_node([1.4, 0.0, 0.0])
    pc_ = coords.add_node([COS30, 0.0, SIN30])
    pd = coords.add_node([1.4 * COS30, 0.0, 0.7])
    pe = coords.add_node([COS45, 0.0, COS45])
    pg = coords.add_node([1.0, 0.0, 1.39])
    ph = coords.add_node([0.7071, 0.0, 1.79])
    pi = coords.add_node([1.0, 0.0, 1.79])
    bottom = pc.mesh.line(pa, pb, 2, "SEG3")
    outer = pc.mesh.consolidate(
        pc.mesh.arc(pb, origin, pd, 4, "SEG3")
        | pc.mesh.line(pd, pg, 4, "SEG3")
        | pc.mesh.line(pg, pi, 2, "SEG3")
    )
    top = pc.mesh.line(pi, ph, 2, "SEG3")
    inner = pc.mesh.consolidate(
        pc.mesh.line(ph, pe, 4, "SEG3")
        | pc.mesh.arc(pe, origin, pc_, 2, "SEG3")
        | pc.mesh.arc(pc_, origin, pa, 4, "SEG3")
    )
    section = pc.mesh.transfinite(bottom, outer, top, inner)
    solid = pc.mesh.revolve(
        section, math.pi / 2.0, N_TURN, [0.0, 0.0, 0.0], [0.0, 0.0, 1.0]
    )
    plane_y0 = pc.mesh.points_on_plane(solid, [0.0, 0.0, 0.0], [0.0, 1.0, 0.0])
    plane_x0 = pc.mesh.points_on_plane(solid, [0.0, 0.0, 0.0], [1.0, 0.0, 0.0])
    flat_faces = pc.mesh.consolidate(
        pc.mesh.points_on_plane(solid, [0.0, 0.0, 0.0], [0.0, 0.0, 1.0])
        | pc.mesh.points_on_plane(solid, [0.0, 0.0, 1.79], [0.0, 0.0, 1.0])
    )

    fes = pc.FiniteElementSpace(solid)
    elasticity = pc.model.elasticity(fes, "full_3d")
    model = (
        elasticity
        | pc.model.dirichlet(plane_y0, elasticity, "u_y")
        | pc.model.dirichlet(plane_x0, elasticity, "u_x")
        | pc.model.dirichlet(flat_faces, elasticity, "u_z")
    )
    materials = pc.element_field.material_field(
        model, [("E", E), ("nu", NU), ("alpha", ALPHA)]
    )
    # T = √(x² + y²) + z at the nodes.
    x = pc.node_field.positions(solid, ["X"]).rename_component("X", "T")
    y = pc.node_field.positions(solid, ["Y"]).rename_component("Y", "T")
    z = pc.node_field.positions(solid, ["Z"]).rename_component("Z", "T")
    temperature = (x * x + y * y) ** 0.5 + z
    eps_th = pc.element_field.thermal_strain(
        model, pc.element_field.interp_to_gauss(temperature, fes), materials, T_REF
    )
    sigma_th = pc.element_field.elastic_stress(model, eps_th, materials)
    forces = (
        pc.node_field.divergence(sigma_th, "sigma")
        .rename_component("div_sigma_x", "f_x")
        .rename_component("div_sigma_y", "f_y")
        .rename_component("div_sigma_z", "f_z")
    )
    u = pc.solver.solve(pc.matrix.stiffness(model, materials), forces)

    strain = pc.element_field.strain(model, u, materials)
    stress = pc.element_field.elastic_stress(model, strain, materials) - sigma_th
    at_nodes = pc.node_field.to_nodes(stress)

    if out:
        solid.plot(
            title="elas10 — axial stress σ_zz (MPa)",
            field=at_nodes * 1e-6,
            component="sigma_zz",
            cmap="viridis",
            save=os.path.join(out, "sigma_zz.svg"),
        )
    return {"szz_A": at_nodes.value(pa, "sigma_zz") * 1e-6}


if __name__ == "__main__":
    print(main("."))
