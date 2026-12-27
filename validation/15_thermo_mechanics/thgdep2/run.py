"""thgdep2 — a computation stopped then resumed by extending its list of times, QUA4.

Problem: a square of side 1, in plane strain, is pulled and heated on its upper side.
Both loads are nodal, computed once on the initial square, and grow with time up to
t = 2. The square stretches along y and narrows along x: the same heat crosses a
longer and narrower part, so the upper side is hotter than on the initial square.
The computation runs up to t = 1; its list of times is then extended to t = 2, and it
is resumed from the state reached.
Reference: the uniform conduction through the deformed square, whose upper side is at
T = q/k·(1 + u_y)/(1 + u_x), with the displacements of the same computation.

Compared: the gap between the computed temperature and this formula at t = 1 and
t = 2, then the temperature and the displacements themselves.

Mesh and times: the `.dgibi` file's — 5 x 3 QUA4, times 0 and 1, then 0, 1 and 2.

Running::

    python validation/15_thermo_mechanics/thgdep2/run.py
"""

import pyrucast as pc

SIDE, NX, NY = 1.0, 5, 3  # m, cells along x and y
E, NU, ALPHA = 2e9, 0.25, 1e-6  # Pa, -, 1/K
K = 100.0  # W/m/K
TRACTION = 1e8  # Pa, on the upper side at t = 2
FLUX = 300.0  # W/m², into the upper side at t = 2
LOAD = [(0.0, 0.0), (1.0, 0.5), (2.0, 1.0)]  # (time, load factor)
FIRST_TIMES = [0.0, 1.0]
ALL_TIMES = [0.0, 1.0, 2.0]


def main(out: str | None = None) -> dict[str, float]:
    coords = pc.Coords(2)
    origin = coords.add_node([0.0, 0.0])
    bottom = pc.mesh.line(origin, coords.add_node([SIDE, 0.0]), NX)
    square = pc.mesh.extrude(bottom, [0.0, SIDE], NY)
    left = pc.mesh.points_on_line(square, [0.0, 0.0], [0.0, SIDE])
    top = pc.mesh.elements_on(
        pc.mesh.border(square),
        pc.mesh.points_on_line(square, [0.0, SIDE], [SIDE, SIDE]),
    )

    fes = pc.FiniteElementSpace(square)
    conduction = pc.model.heat_conduction(fes)
    solid = pc.model.elasticity(fes, "plane_strain", strain_measure="hencky")
    model = (
        conduction
        | solid
        | pc.model.dirichlet(bottom, conduction, "T")
        | pc.model.dirichlet(bottom, solid, "u_y")
        | pc.model.dirichlet(left, solid, "u_x")
    )
    materials = pc.element_field.material_field(
        model, [("k", K), ("E", E), ("nu", NU), ("alpha", ALPHA)]
    )

    # Nodal forces and heats of the initial square: they do not follow the side.
    top_space = pc.FiniteElementSpace(top)
    full = pc.NodeField.empty()
    for target, dual, density in ((solid, "f_y", TRACTION), (conduction, "q", FLUX)):
        load = pc.model.flux(top_space, target, dual)
        values = pc.element_field.material_field(load, [(f"phi_{dual}", density)])
        full = full | pc.node_field.external_forces(load, values)

    data = {
        "model": model,
        "times": FIRST_TIMES,
        "materials": materials,
        "loads": pc.Evolution([(t, full * a) for t, a in LOAD], abscissa_type="t"),
        "coherence": True,
    }
    pc.stepping.step_by_step(data)
    # Each call starts a new list of results: the last record of this one is kept.
    reached = data["results"][-1]

    # The same table, with the longer list of times. The first instant of `times` is
    # the one of `initial`: the instants before the state reached are left out.
    data["times"] = [t for t in ALL_TIMES if t >= reached["time"]]
    data["initial"] = {
        name: reached[name] for name in ("displacement", "behaviour", "temperature")
    }
    pc.stepping.step_by_step(data)

    values = {}
    for i, record in enumerate((reached, data["results"][-1]), start=1):
        t, factor = LOAD[i]
        assert record["time"] == t
        u_x = record["displacement"].min("u_x")
        u_y = record["displacement"].max("u_y")
        temperature = record["temperature"].max("T")
        expected = factor * FLUX / K * (1.0 + u_y) / (1.0 + u_x)
        values[f"gap_{i}"] = abs(temperature - expected)
        values[f"T_{i}"] = temperature
        values[f"uy_{i}"] = u_y
        values[f"ux_{i}"] = u_x
    return values


if __name__ == "__main__":
    print(main("."))
