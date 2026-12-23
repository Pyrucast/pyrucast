"""elas15 — one Timoshenko element, bent and sheared in its two planes.

Problem: a cantilever of length 1 (E = 1, ν = 0.3, A = A_s = 2.6, I = 1, so
G·A_s = 1) is loaded at its free end in four ways: a unit moment about z, a
unit moment about y, then a unit force along y and one along z, each with the
end moment that makes the bending moment antisymmetric along the beam. Each
state is computed with the element drawn from the clamp to the tip (a) and
from the tip to the clamp (b). In the tip's local frame of (b), M_z and V_z
change sign: they are read with the opposite sign.

Mesh: the `.dgibi` file's — one element.

Running::

    python validation/01_elasticity/elas15/run.py
"""

import pyrucast as pc

E, NU = 1.0, 0.3
SECTION, INERTIA = 2.6, 1.0

# For each state: the loads at the tip, then the displacement, the rotation and
# the section force read.
STATES = {
    "bend_z": ({"m_z": 1.0}, "u_y", "r_z", "M_z"),
    "bend_y": ({"m_y": 1.0}, "u_z", "r_y", "M_y"),
    "shear_y": ({"f_y": 1.0, "m_z": -0.5}, "u_y", "r_z", "V_y"),
    "shear_z": ({"f_z": 1.0, "m_y": 0.5}, "u_z", "r_y", "V_z"),
}


def main(out: str | None = None) -> dict[str, float]:
    values = {}
    for direction in ("a", "b"):
        coords = pc.Coords(3)
        clamped = coords.add_node([0.0, 0.0, 0.0])
        tip = coords.add_node([1.0, 0.0, 0.0])
        if direction == "a":
            line = pc.mesh.line(clamped, tip, 1)
        else:
            line = pc.mesh.line(tip, clamped, 1)
        beam = pc.model.timoshenko(
            pc.FiniteElementSpace(line, interpolation="MODEL_EMBEDDED")
        )
        model = beam
        for variable in beam.primal_vars():
            model = model | pc.model.dirichlet(
                pc.mesh.poi1_from_nodes([clamped]), beam, variable
            )
        materials = pc.element_field.material_field(
            model,
            [
                ("E", E),
                ("G", E / (2.0 * (1.0 + NU))),
                ("A", SECTION),
                ("A_sy", SECTION),
                ("A_sz", SECTION),
                ("I_y", INERTIA),
                ("I_z", INERTIA),
                ("J", INERTIA),
            ],
        )
        stiffness = pc.matrix.stiffness(model, materials)
        for state, (loads, displacement, rotation, force) in STATES.items():
            load = pc.NodeField(pc.mesh.poi1_from_nodes([tip]), list(loads))
            for component, value in loads.items():
                load[0].set_value(tip, component, value)
            u = pc.solver.solve(stiffness, load)
            strain = pc.element_field.strain(beam, u, materials)
            forces = pc.element_field.integrate_behavior(
                beam, pc.element_field.initial_state(beam, materials), strain, materials
            )
            sign = -1.0 if direction == "b" and force in ("M_z", "V_z") else 1.0
            values[f"{state}_u_{direction}"] = u.value(tip, displacement)
            values[f"{state}_r_{direction}"] = u.value(tip, rotation)
            values[f"{state}_f_{direction}"] = sign * forces[0].value(0, 0, force)
    return values


if __name__ == "__main__":
    print(main("."))
