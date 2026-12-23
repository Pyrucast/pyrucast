"""test_pres_cham — cantilever of T section under a pressure that grows along its length.

Problem: a beam of length 0.2 m, whose section is a T 30 mm high and 40 mm wide, is
clamped at x = 0. Its upper face carries a pressure that grows from zero at the clamped
end to 4 MPa at the free end, reached in two time steps. The pressure is given in two
ways: (1) by a field at the nodes of the face; (2) by a field on its elements. Both must
give the same deflection at the free end. The resultant of the pressure is known: the
mean pressure, 2 MPa, times the area of the face.

Mesh: the `.dgibi` file's — 32 QUA4 on the section, 50 layers of HEX8 along the beam.

Running::

    python validation/01_elasticity/test_pres_cham/run.py
"""

import os

import pyrucast as pc

E, NU = 200e9, 0.3  # Pa, —
LENGTH = 0.2  # m
WEB, WING, HEIGHT = 0.004, 0.02, 0.03  # half-widths and height of the T, m
FLANGE = 0.022  # height of the underside of the flange, m
AXIS = 0.0225  # height, on the symmetry axis, of the node level with FLANGE, m
N_LAYERS = 50
PRESSURE = 2e6  # at the free end for a load factor of 1, Pa
LOAD = [(0.0, 0.0), (5.0, 1.0), (10.0, 2.0)]  # (time, load factor)


def main(out: str | None = None) -> dict[str, float]:
    coords = pc.Coords(3)
    # The right half of the section, in the plane x = 0.
    foot = coords.add_node([0.0, 0.0, 0.0])
    foot_side = coords.add_node([0.0, WEB, 0.0])
    corner = coords.add_node([0.0, WEB, FLANGE])
    middle = coords.add_node([0.0, 0.0, AXIS])
    top = coords.add_node([0.0, 0.0, HEIGHT])
    top_side = coords.add_node([0.0, WEB, HEIGHT])
    web = pc.mesh.transfinite(
        pc.mesh.line(foot, foot_side, 1),
        pc.mesh.line(foot_side, corner, 6),
        pc.mesh.line(corner, middle, 1),
        pc.mesh.line(middle, foot, 6),
    )
    root = pc.mesh.line(corner, top_side, 2)
    flange = pc.mesh.transfinite(
        pc.mesh.line(middle, corner, 1),
        root,
        pc.mesh.line(top_side, top, 1),
        pc.mesh.line(top, middle, 2),
    )
    wing = pc.mesh.extrude(root, [0.0, WING - WEB, 0.0], 4)
    half = web | flange | wing
    mirrored = pc.mesh.symmetry_plane(
        half, [0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]
    )
    section = pc.mesh.consolidate(pc.mesh.merge_nodes(half | mirrored, 1e-9))
    beam = pc.mesh.extrude(section, [LENGTH, 0.0, 0.0], N_LAYERS)
    upper_face = pc.mesh.consolidate(
        pc.mesh.elements_on(
            pc.mesh.skin(beam),
            pc.mesh.points_on_plane(beam, [0.0, 0.0, HEIGHT], [0.0, 0.0, 1.0]),
        )
    )
    tip = beam.nearest_node([LENGTH, 0.0, HEIGHT])

    elasticity = pc.model.elasticity(pc.FiniteElementSpace(beam), "full_3d")
    model = elasticity
    for variable in elasticity.primal_vars():
        model = model | pc.model.dirichlet(section.to_poi1(), elasticity, variable)
    materials = pc.element_field.material_field(model, [("E", E), ("nu", NU)])

    face_space = pc.FiniteElementSpace(upper_face)
    pressure = pc.model.flux(face_space, elasticity, "n")
    x_nodes = pc.node_field.positions(upper_face, ["X"])
    # (1) The pressure at the nodes, interpolated to the Gauss points of the face.
    p_nodes = PRESSURE * (x_nodes / LENGTH)
    p_1 = pc.element_field.interp_to_gauss(p_nodes, face_space)
    # (2) The pressure computed at the Gauss points of each element of the face.
    p_2 = PRESSURE * (pc.element_field.interp_to_gauss(x_nodes, face_space) / LENGTH)

    values = {}
    for name, p in (("nodes", p_1), ("elements", p_2)):
        # The normal of the face points out of the beam: φ_n = −p.
        density = (-p).rename_component("X", "phi_n")
        force = pc.node_field.external_forces(pressure, density)
        data = {
            "model": model,
            "times": [t for t, _ in LOAD],
            "materials": materials,
            "loads": pc.Evolution([(t, force * f) for t, f in LOAD], abscissa_type="t"),
        }
        pc.stepping.step_by_step(data)
        u = data["results"][-1]["displacement"]
        values[f"force_{name}"] = LOAD[-1][1] * force.sum("f_z")
        values[f"uz_{name}"] = u.value(tip, "u_z")
    values["difference"] = abs(values["uz_nodes"] - values["uz_elements"])

    if out:
        section.plot(
            view=(0.0, 0.0, 1.0),  # along the axis of the beam
            title="test_pres_cham — QUA4 mesh of the section",
            save=os.path.join(out, "section.svg"),
        )
    return values


if __name__ == "__main__":
    print(main("."))
