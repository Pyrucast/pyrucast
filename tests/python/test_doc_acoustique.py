"""Examples of the « Acoustique et couplage fluide-structure » page of the book.

A square spruce plate, clamped on its edge, over a box of air open at the
bottom: the air alone, then the plate and the air coupled on their wall.
"""

import math

import pyrucast

# ANCHOR: acoustique
c = pyrucast.Coords(3)
a, b = c.add_node([0.0, 0.0, 0.0]), c.add_node([0.2, 0.0, 0.0])
plate = pyrucast.mesh.extrude(pyrucast.mesh.line(a, b, 6), [0.0, 0.2, 0.0], 6, "QUA4")
# The air is built on the plate's nodes: they are the wall.
air = pyrucast.mesh.extrude(plate, [0.0, 0.0, -0.1], 4)
bottom = pyrucast.mesh.points_on_plane(air, [0.0, 0.0, -0.1], [0.0, 0.0, 1.0])
edge = pyrucast.mesh.border(plate)

table = pyrucast.model.shell(
    pyrucast.FiniteElementSpace(plate), "kirchhoff", symmetry="orthotropic"
)
clamped = table
for var in ["u_x", "u_y", "u_z", "r_x", "r_y", "r_z"]:
    clamped = clamped | pyrucast.model.dirichlet(edge, table, var)
fluid = pyrucast.model.acoustic_fluid(pyrucast.FiniteElementSpace(air))
print(fluid[0].primal_vars())  # ['p', 'phi']
opened = (
    fluid
    | pyrucast.model.dirichlet(bottom, fluid, "p")
    | pyrucast.model.dirichlet(bottom, fluid, "phi")
)
wall = pyrucast.model.fluid_structure(pyrucast.FiniteElementSpace(plate), table, fluid)

materials = (
    pyrucast.element_field.material_field(
        table,
        [
            ("E_1", 6.322e9),
            ("E_2", 0.78e9),
            ("nu_12", 0.59),
            ("G_12", 0.854e9),
            ("h", 0.002),
            ("rho", 444.0),
            ("V1X", 0.0),
            ("V1Y", 1.0),
            ("V1Z", 0.0),
        ],
    )
    | pyrucast.element_field.material_field(fluid, [("rho", 1.2), ("c", 340.0)])
    | pyrucast.element_field.material_field(wall, [("rho_fluid", 1.2)])
)


def frequencies(stiff, heavy, count, near_hz):
    k = pyrucast.matrix.stiffness(stiff, materials)
    m = pyrucast.matrix.mass(heavy, materials)
    modes = pyrucast.solver.eigen(k, m, count, shift=(2.0 * math.pi * near_hz) ** 2)
    return [math.sqrt(mode["eigenvalue"]) / (2.0 * math.pi) for mode in modes]


# The air alone, the plate rigid: a quarter wave, c/4L = 850 Hz.
alone = frequencies(opened, fluid, 1, 500.0)
print(f"{alone[0]:.0f} Hz")
# The plate and the air, coupled.
coupled = clamped | opened | wall
print([f"{f:.1f}" for f in frequencies(coupled, coupled, 3, 100.0)])
# ANCHOR_END: acoustique

assert abs(alone[0] - 850.0) < 0.02 * 850.0
