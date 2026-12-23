"""flslic4 — a cylindrical shell vibrating in a ring of water.

Problem: two coaxial steel cylinders, 0.04 m thick and 1 m high, of radii 1 and
1.3 m, hold water between them. The outer one is clamped everywhere; the inner
one is free, but cannot move along its axis z. Its mode with three waves around
the axis pushes the water back and forth, which lowers its frequency.
Reference: a computation of the `.dgibi` file's authors on a meridian, with
Fourier harmonics around the axis (n = 3): 47.491 Hz, generalised mass 2563.1 kg.

Mesh: the `.dgibi` file's — a quarter of the cylinders, 10 divisions around and
5 along the axis: QUA4 thick shells, and 5 layers of HEX8 of water between them.
The plane y = 0 is a plane of symmetry, the plane x = 0 of antisymmetry.

Running::

    python validation/12_dynamics/flslic4/run.py
"""

import math
import os

import pyrucast as pc

R_IN, R_OUT, HEIGHT, THICKNESS = 1.0, 1.3, 1.0, 0.04  # m
E, NU, RHO = 2.1e11, 0.3, 7900.0
RHO_WATER, C_WATER = 1000.0, 1435.0  # kg/m³, m/s
N_AROUND, N_ALONG, N_RADIUS = 10, 5, 5
NEAR_WET, NEAR_DRY = 40.0, 75.0  # Hz, where to look for the mode
ORIGIN, AXIS = [0.0, 0.0, 0.0], [0.0, 0.0, 1.0]


def main(out: str | None = None) -> dict[str, float]:
    coords = pc.Coords(3)

    def quarter(radius: float) -> pc.Mesh:
        bottom = coords.add_node([radius, 0.0, 0.0])
        top = coords.add_node([radius, 0.0, HEIGHT])
        line = pc.mesh.line(bottom, top, N_ALONG)
        return pc.mesh.revolve(line, math.pi / 2.0, N_AROUND, ORIGIN, AXIS)

    inner, outer = quarter(R_IN), quarter(R_OUT)
    # From the outer shell to the inner one, the way the normals of the shells
    # allow: the cells are right-handed, and their faces point out of the water.
    water = pc.mesh.sweep(outer, inner, N_RADIUS)

    shells = pc.model.shell(pc.FiniteElementSpace(inner | outer), "thick")
    symmetry = pc.mesh.points_on_plane(inner, ORIGIN, [0.0, 1.0, 0.0])
    antisymmetry = pc.mesh.points_on_plane(inner, ORIGIN, [1.0, 0.0, 0.0])
    supports = [
        (symmetry, ("u_y", "r_x", "r_z")),
        (antisymmetry, ("u_y", "r_x")),
        (pc.mesh.to_poi1(inner), ("u_z",)),
        (pc.mesh.to_poi1(outer), ("u_x", "u_y", "u_z", "r_x", "r_y", "r_z")),
    ]
    dry = shells
    for nodes, variables in supports:
        for variable in variables:
            dry = dry | pc.model.dirichlet(nodes, shells, variable)

    # The water, held by nothing but p = phi = 0 on the plane of antisymmetry:
    # its other faces are the shells and rigid walls.
    fluid = pc.model.acoustic_fluid(pc.FiniteElementSpace(water))
    walls = pc.model.fluid_structure(
        pc.FiniteElementSpace(inner | outer), shells, fluid
    )
    middle = pc.mesh.points_on_plane(water, ORIGIN, [1.0, 0.0, 0.0])
    wet = dry | fluid | walls
    for variable in ("p", "phi"):
        wet = wet | pc.model.dirichlet(middle, fluid, variable)

    materials = (
        pc.element_field.material_field(
            shells, [("E", E), ("nu", NU), ("h", THICKNESS), ("rho", RHO)]
        )
        | pc.element_field.material_field(fluid, [("rho", RHO_WATER), ("c", C_WATER)])
        | pc.element_field.material_field(walls, [("rho_fluid", RHO_WATER)])
    )

    def mode_near(model: pc.Model, frequency: float) -> dict:
        stiffness = pc.matrix.stiffness(model, materials)
        mass = pc.matrix.mass(model, materials)
        shift = (2.0 * math.pi * frequency) ** 2
        return pc.solver.eigen(stiffness, mass, 1, shift=shift)[0]

    mode, dry_mode = mode_near(wet, NEAR_WET), mode_near(dry, NEAR_DRY)
    shape = mode["shape"]
    # The point of the inner shell on the axis x, where |u_x| is largest.
    crest = inner.node(0, 0, 0)
    u_x = shape.value(crest, "u_x")

    if out:
        pressure = shape.filter_components("p") * (1e-6 / u_x)
        water.plot(
            view=(30.0, 55.0, 1.0),
            field=pressure,
            smooth=2,
            cmap="coolwarm",
            title="flslic4 — pressure in the water (kPa) for u_x = 1 mm",
            save=os.path.join(out, "pressure.svg"),
        )
    return {
        "frequency": math.sqrt(mode["eigenvalue"]) / (2.0 * math.pi),
        # Of the four quarters, for u_x = 1 at the crest.
        "mass": 4.0 * mode["generalized_mass"] / u_x**2,
        "dry_frequency": math.sqrt(dry_mode["eigenvalue"]) / (2.0 * math.pi),
        "pressure": 1e-6 * shape.value(crest, "p") / u_x,
    }


if __name__ == "__main__":
    print(main("."))
