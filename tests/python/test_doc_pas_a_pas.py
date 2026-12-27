"""Source of the examples of `book/src/pas-a-pas.md`.

Every block of the page comes from here through `{{#include …:anchor}}`. The
setup lives outside the anchors. See `book/src/developper/documentation-et-tests.md`.

The code lives at module level, not inside test functions (mdbook does not
strip the indentation of an included excerpt): pytest runs it at collection.
"""

import pyrucast as pc


def _plate():
    """A 4×2 QUA4 plate on [0, 2]×[0, 1]: conduction and plane-stress
    plasticity on the same mesh, the left edge heated, the plate held on its
    left (in x) and bottom (in y) edges."""
    c = pc.Coords(2)
    grid = [c.add_node([0.5 * i, 0.5 * j]) for j in range(3) for i in range(5)]

    def node(i, j):
        return grid[j * 5 + i]

    mesh = pc.Mesh(c, "QUA4")
    for j in range(2):
        for i in range(4):
            mesh.unit().add_cell(
                [node(i, j), node(i + 1, j), node(i + 1, j + 1), node(i, j + 1)]
            )
    fes = pc.FiniteElementSpace(mesh)

    def hold(target, nodes, variable):
        constraint = pc.model.dirichlet(
            pc.mesh.poi1_from_nodes(nodes), target, variable
        )
        return constraint, constraint.multiplier_mesh()

    left = [node(0, j) for j in range(3)]
    bottom = [node(i, 0) for i in range(5)]
    conduction = pc.model.heat_conduction(fes)
    solid = pc.model.plasticity_perfect(fes, "plane_stress")
    heater, heater_support = hold(conduction, left, "T")
    unheated = (
        conduction | solid | hold(solid, left, "u_x")[0] | hold(solid, bottom, "u_y")[0]
    )
    return mesh, node, unheated, heater, heater_support


mesh, node, unheated, heater, heater_support = _plate()
model = unheated | heater


def _imposed_temperature(value):
    return pc.NodeField(heater_support, [("imposed", value)])


# ANCHOR: data
# The left edge goes from 20 to 220 °C; the modulus halves on the way.
materials = pc.element_field.material_field(
    model,
    [
        ("k", 1.0),
        ("rho", 1.0),
        ("cp", 1.0),
        ("E", 200e9),
        ("nu", 0.3),
        ("alpha", 1.2e-5),
        ("sigma_y", 250e6),
    ],
)
modulus = pc.Evolution(
    [(20.0, 200e9), (220.0, 100e9)],
    abscissa_type="T",
    ordinate_type="E",
    out_of_range="extrapolate",
)
data = {
    "model": model,  # heat + mechanics + supports
    "times": [0.0, 100.0, 200.0, 400.0],  # the instants computed
    "materials": materials,  # a field, or an Evolution of fields
    "material_laws": modulus,  # E(T), applied to the temperature
    "loads": pc.Evolution(
        [(0.0, _imposed_temperature(20.0)), (100.0, _imposed_temperature(220.0))],
        out_of_range="clamp",
        abscissa_type="t",
    ),
    "initial": {"temperature": pc.NodeField(mesh, ["T"]) + 20.0},
    "t_ref": 20.0,  # the stress-free temperature
}
# ANCHOR_END: data

# ANCHOR: run
pc.stepping.step_by_step(data)
for record in data["results"]:
    print(record["time"], record["iterations"], record["converged"])
# ANCHOR_END: run

assert [r["time"] for r in data["results"]] == [0.0, 100.0, 200.0, 400.0]
assert all(r["converged"] for r in data["results"])

# ANCHOR: results
last = data["results"][-1]
last["temperature"]  # T at the nodes
last["displacement"]  # u, multipliers left out
last["reactions"]  # the forces the supports exert, the heat they bring in, −Cᵀλ
last["behaviour"]  # stresses, internal variables, strains at the Gauss points
# ANCHOR_END: results

# Heated, the free plate expands without stress: the heat has spread to
# 220 °C everywhere by the last instant.
assert abs(last["temperature"].value(node(4, 2), "T") - 220.0) < 1e-3
assert abs(last["displacement"].value(node(4, 2), "u_x") - 1.2e-5 * 200.0 * 2.0) < 1e-8
assert last["behaviour"].abs().max("sigma_xx") < 1e3

# ANCHOR: resume
# Two more instants, from the last record: the times up to it are skipped.
resumed = data | {
    "times": [0.0, 100.0, 200.0, 400.0, 600.0, 800.0],
    "initial": data["results"][-1],
}
pc.stepping.step_by_step(resumed)
# ANCHOR_END: resume

assert [r["time"] for r in resumed["results"]] == [400.0, 600.0, 800.0]


# ANCHOR: change
# The heater is taken away once the far corner has reached 100 °C.
def remove_the_heater(data, state):
    if state.temperature.value(node(4, 2), "T") > 100.0:
        return {"model": unheated}


switched_off = data | {
    "times": [10.0 * i for i in range(41)],
    "hooks": {"after_step": remove_the_heater},
}
pc.stepping.step_by_step(switched_off)
# ANCHOR_END: change

# Without the heater nothing leaves the plate: its temperature evens out at the
# mean it had, instead of going up to that of the heater.
means = [
    pc.measure.integral(r["temperature"], "T", pc.FiniteElementSpace(mesh)) / 2.0
    for r in switched_off["results"]
]
removal = next(
    i
    for i, r in enumerate(switched_off["results"])
    if r["temperature"].value(node(4, 2), "T") > 100.0
)
assert abs(means[-1] - means[removal]) < 1e-6 * means[removal]
assert abs(switched_off["results"][-1]["temperature"].min("T") - means[-1]) < 1e-3
assert means[-1] < 200.0

# ANCHOR: procedures
# The same computation, one function at a time: what step_by_step does.
options = pc.stepping.resolve_options(data)
problem = pc.stepping.describe_problem(data, options)
state = pc.stepping.initial_state(data, problem, options)
instant, _ = pc.stepping.adjust_time_step(state, 100.0, None)
heat = pc.stepping.heat_step(data, problem, state, instant, state.solution, options)
mechanics = pc.stepping.mechanical_step(
    data, problem, state, instant, heat.temperature, options
)
end_materials = pc.stepping.materials_at(problem, heat.temperature, instant)
# ANCHOR_END: procedures

assert mechanics.converged
assert abs(
    mechanics.solution.value(node(4, 2), "u_x")
    - data["results"][1]["displacement"].value(node(4, 2), "u_x")
) <= 1e-9 * abs(data["results"][1]["displacement"].value(node(4, 2), "u_x"))
assert end_materials.min("E") < 200e9  # softened by the heat
recorded = {"results": []}
pc.stepping.store_step(recorded, problem, state, options, initial=True)
assert recorded["results"][0]["time"] == 0.0
