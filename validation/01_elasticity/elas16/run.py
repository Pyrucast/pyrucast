"""elas16 — simply supported beam under a uniform load, Timoshenko, from slender to deep.

Problem: a beam of span L = 1 m rests on two simple supports and carries
q = 1 N/m. Half of it is meshed, from mid-span to the support. The deflection
at mid-span, divided by q·L⁴/24EI, is 5/16 + (t/L)²·(1 + ν)/2, the second term
being the shear; it is checked for t/L from 1e-4 to 10.

Mesh: the `.dgibi` file's — 50 Timoshenko elements. The load is the `.dgibi` file's: each
element gives q·l/2 to its two nodes.

Running::

    python validation/01_elasticity/elas16/run.py
"""

import pyrucast as pc

Q, E, NU, SPAN, WIDTH = 1.0, 1e10, 0.3, 1.0, 1.0
N = 50
THICKNESSES = [1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0]
STIFF = 1e10  # the inertias the bending in x-z does not use


def main(out: str | None = None) -> dict[str, float]:
    coords = pc.Coords(3)
    middle = coords.add_node([0.0, 0.0, 0.0])
    support = coords.add_node([SPAN / 2.0, 0.0, 0.0])
    half = pc.mesh.line(middle, support, N)
    every_node = pc.mesh.to_poi1(half)
    on_middle = pc.mesh.poi1_from_nodes([middle])
    on_support = pc.mesh.poi1_from_nodes([support])

    beam = pc.model.timoshenko(
        pc.FiniteElementSpace(half, interpolation="MODEL_EMBEDDED")
    )
    loading = pc.model.flux(pc.FiniteElementSpace(half), beam, "f_z")
    model = beam | loading
    for variable in ("u_y", "r_x", "r_z"):
        model = model | pc.model.dirichlet(every_node, beam, variable)
    for variable in ("u_x", "r_y"):
        model = model | pc.model.dirichlet(on_middle, beam, variable)
    model = model | pc.model.dirichlet(on_support, beam, "u_z")

    values = {}
    for i, t in enumerate(THICKNESSES):
        section, inertia = WIDTH * t, WIDTH * t**3 / 12.0
        materials = pc.element_field.material_field(
            model,
            [
                ("E", E),
                ("G", E / (2.0 * (1.0 + NU))),
                ("A", section),
                ("I_y", inertia),
                ("I_z", STIFF),
                ("J", STIFF),
                ("A_sy", section),
                ("A_sz", section),
                ("phi_f_z", Q),
            ],
        )
        forces = pc.node_field.external_forces(model, materials)
        u = pc.solver.solve(pc.matrix.stiffness(model, materials), forces)
        unit = Q * SPAN**4 / (24.0 * E * inertia)
        values[f"w_{i + 1}"] = u.value(middle, "u_z") / unit
    return values


if __name__ == "__main__":
    print(main("."))
