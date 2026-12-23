"""vibr13 — bending vibrations of a cantilever tube under tension.

Problem: a tube 0.5 m long, clamped at one end, is pulled by an axial force of
150 N at the other, which stiffens it in bending. Its first ten frequencies in
the plane x-y are computed with Timoshenko beams, then with Bernoulli beams.
Reference: the frequencies the `.dgibi` file quotes, computed with another code.

Mesh: the `.dgibi` file's — 50 beam elements.

Running::

    python validation/12_dynamics/vibr13/run.py
"""

import math

import pyrucast as pc

E, NU, RHO = 9.8e10, 0.3, 6550.0
LENGTH, R_OUT, R_IN = 0.5, 4.75e-3, 4.18e-3
SECTION = math.pi * (R_OUT**2 - R_IN**2)
INERTIA = math.pi * ((2.0 * R_OUT) ** 4 - (2.0 * R_IN) ** 4) / 64.0
SHEAR_SECTION = SECTION / 2.0
TENSION = 150.0  # N
N = 50
N_MODES = 10


def frequencies(line, clamped, tip, interpolation: str) -> list[float]:
    fes = pc.FiniteElementSpace(line, interpolation=interpolation)
    if interpolation == "HERMITE3":
        beam = pc.model.bernoulli(fes)
    else:
        beam = pc.model.timoshenko(fes)
    model = beam
    for variable in ("u_x", "u_y", "r_y", "r_z"):
        model = model | pc.model.dirichlet(clamped, beam, variable)
    for variable in ("u_z", "r_x"):
        model = model | pc.model.dirichlet(pc.mesh.to_poi1(line), beam, variable)
    materials = pc.element_field.material_field(
        model,
        [
            ("E", E),
            ("G", E / (2.0 * (1.0 + NU))),
            ("A", SECTION),
            ("I_y", INERTIA),
            ("I_z", INERTIA),
            ("J", 2.0 * INERTIA),
            ("A_sy", SHEAR_SECTION),
            ("A_sz", SHEAR_SECTION),
            ("rho", RHO),
        ],
    )
    stiffness = pc.matrix.stiffness(model, materials)
    load = pc.NodeField(pc.mesh.poi1_from_nodes([tip]), ["f_x"])
    load[0].set_value(tip, "f_x", TENSION)
    u = pc.solver.solve(stiffness, load)
    strain = pc.element_field.strain(beam, u, materials)
    forces = pc.element_field.integrate_behavior(
        beam, pc.element_field.initial_state(beam, materials), strain, materials
    )
    prestressed = stiffness + pc.matrix.geometric(beam, materials, forces)
    mass = pc.matrix.mass(beam, materials)
    modes = pc.solver.eigen(prestressed, mass, N_MODES)
    return [math.sqrt(m["eigenvalue"]) / (2.0 * math.pi) for m in modes]


def main(out: str | None = None) -> dict[str, float]:
    coords = pc.Coords(3)
    clamp = coords.add_node([0.0, 0.0, 0.0])
    tip = coords.add_node([LENGTH, 0.0, 0.0])
    line = pc.mesh.line(clamp, tip, N)
    clamped = pc.mesh.poi1_from_nodes([clamp])

    timoshenko = frequencies(line, clamped, tip, "MODEL_EMBEDDED")
    bernoulli = frequencies(line, clamped, tip, "HERMITE3")
    values = {f"timoshenko_{i + 1}": f for i, f in enumerate(timoshenko)}
    values |= {f"bernoulli_{i + 1}": f for i, f in enumerate(bernoulli)}
    return values


if __name__ == "__main__":
    print(main("."))
