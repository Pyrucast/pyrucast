"""Source of the examples of `book/src/algorithmes/champs.md`.

Every block of the page comes from here through `{{#include …:anchor}}`. The setup lives outside the anchors. See
`book/src/developper/documentation-et-tests.md`.

**The code lives at module level, not inside test functions**: mdbook does not
strip the indentation of an included excerpt, so a block anchored inside a
function would show up shifted by four spaces. pytest therefore runs this file
at **collection** time; an example that breaks is a collection error, with a
full traceback and a non-zero exit code.
"""

import math

import pyrucast


def _plate():
    """A plate of two QUA4, its FE space, and its nodes."""
    c = pyrucast.Coords(2)
    n = [
        c.add_node([x, y]) for y in (0.0, 1.0) for x in (0.0, 1.0, 2.0)
    ]  # 0,1,2 at the bottom; 3,4,5 at the top
    mesh = pyrucast.Mesh(c, "QUA4")
    mesh.unit().add_cell([n[0], n[1], n[4], n[3]])
    mesh.unit().add_cell([n[1], n[2], n[5], n[4]])
    return c, mesh, pyrucast.FiniteElementSpace(mesh), n


def _nodal_field(mesh, nodes, components, values, support=None):
    """A `NodeField` on the POI1 zone of the given nodes.

    `support` is handed over as is from one field to the next: two calls to
    `poi1_from_nodes` build two **distinct** supports, and the reductions that
    pair node to node (`xty`) would then return zero.
    """
    support = support or pyrucast.mesh.poi1_from_nodes(nodes)
    return pyrucast.NodeField(support, components, values=values)


# ── Selection: from a field to a mesh ───────────────────────────────────────


# ── select ─────────────────────────────────────────────────

_, mesh, fes, n = _plate()
temperature = _nodal_field(
    mesh, n, ["T"], [[t] for t in (10.0, 50.0, 90.0, 30.0, 70.0, 100.0)]
)
sigma = pyrucast.ElementField(fes, [("vm", 300e6)])
# ANCHOR: mesh-select
# Nodes whose temperature lies between 20 and 80 °C (inclusive bounds).
hot = pyrucast.mesh.select(temperature, ge=20.0, le=80.0)

# Cells whose von Mises stress exceeds a threshold (lower bound alone).
critical = pyrucast.mesh.select(sigma, ge=250e6, components=["vm"])
# ANCHOR_END: mesh-select
assert hot.cell_count == 3  # 50, 30, 70
assert critical.cell_count == 2

# ── Mask: same structure, values rewritten ──────────────────────────────────


# ── mask ───────────────────────────────────────────────────

_, mesh, _, n = _plate()
field = _nodal_field(mesh, n, ["v"], [[v] for v in (-2.0, -1.0, 0.0, 1.0, 2.0, 3.0)])
temperature = _nodal_field(
    mesh, n, ["T"], [[t] for t in (10.0, 50.0, 90.0, 30.0, 70.0, 100.0)]
)
# ANCHOR: mask
# Resets a field's negative values to zero, component by component.
positive = field * field.mask(ge=0.0)

# Sugar: comparisons build a mask directly.
positive = field * (field >= 0.0)  # the same thing
hot = temperature > 80.0  # NodeField 0/1
# ANCHOR_END: mask
assert positive[0][n[0], "v"] == 0.0
assert positive[0][n[5], "v"] == 3.0
assert hot[0][n[2], "T"] == 1.0

# ── Components: filter, rename ──────────────────────────────────────────────


# ── filter and rename ──────────────────────────────────────

_, mesh, fes, n = _plate()
solution = _nodal_field(mesh, n, ["u_x", "u_y"], [[0.1, 0.2]] * 6)
model = pyrucast.model.elasticity(fes, "plane_stress")
# ANCHOR: filter_rename
# Removes the Lagrange multipliers from a solve result.
u = solution.filter_components(model.primal_vars())

# Renames a component before exporting.
export = u.rename_component("u_x", "DX")
# ANCHOR_END: filter_rename
assert u.components() == ["u_x", "u_y"]
assert export.components() == ["DX", "u_y"]

# ── indexing ───────────────────────────────────────────────

_, mesh, _, n = _plate()
field = _nodal_field(mesh, n, ["u_x", "u_y"], [[0.1, 0.2]] * 6)
node = n[0]
# ANCHOR: indexing
ux = field["u_x"]  # == filter_components(field, "u_x")
disp = field[["u_x", "u_y"]]  # == filter_components(field, ["u_x", "u_y"])
zone = field[0]  # unchanged: the zone (SubNodeField)
val = field[0][node, "u_x"]  # unchanged: the value at the node
# ANCHOR_END: indexing
assert ux.components() == ["u_x"]
assert disp.components() == ["u_x", "u_y"]
assert zone.node_count == 6
assert val == 0.1

# ── component alignment ────────────────────────────────────

_, mesh, _, n = _plate()
u1 = _nodal_field(mesh, n, ["u_x", "u_y", "u_z"], [[0.1, 0.2, 0.3]] * 6)
u2 = _nodal_field(mesh, n, ["u_x", "u_y"], [[1.0, 1.0]] * 6)
# ANCHOR: alignment
u = u1[u2.components()]  # u1 cut down to u2's set of components
# ANCHOR_END: alignment
assert u.components() == ["u_x", "u_y"]

# ── Element-wise mathematics ────────────────────────────────────────────────


# ── maths ──────────────────────────────────────────────────

_, mesh, _, n = _plate()
temperature = _nodal_field(
    mesh, n, ["T"], [[t] for t in (10.0, 50.0, 90.0, 30.0, 70.0, 100.0)]
)
signal = _nodal_field(mesh, n, ["s"], [[-1.0], [2.0], [-3.0], [4.0], [-5.0], [6.0]])
# ANCHOR: maths
# Exponential attenuation of a temperature field.
damped = pyrucast.field.exp(temperature * -0.1)

# Magnitude of a field (combined with scalar field arithmetic).
amplitude = pyrucast.field.abs(signal)
# ANCHOR_END: maths
assert damped[0][n[0], "T"] > 0.0
assert amplitude[0][n[0], "s"] == 1.0

# ── Reductions to a number ──────────────────────────────────────────────────


# ── xty ────────────────────────────────────────────────────

_, mesh, _, n = _plate()
support = pyrucast.mesh.poi1_from_nodes(n)
forces = _nodal_field(mesh, n, ["f_x", "f_y"], [[1.0, 2.0]] * 6, support)
displacements = _nodal_field(mesh, n, ["u_x", "u_y"], [[0.5, 0.5]] * 6, support)
# ANCHOR: measure-xty
# Work of the nodal forces along the displacement: each displacement component
# multiplies its force.
work = pyrucast.measure.xty(displacements, forces, [("u_x", "f_x"), ("u_y", "f_y")])
# ANCHOR_END: measure-xty
assert work == 6 * (1.0 * 0.5 + 2.0 * 0.5)

# ── psca ───────────────────────────────────────────────────

_, mesh, _, n = _plate()
velocity = _nodal_field(mesh, n, ["v_x", "v_y"], [[3.0, 4.0]] * 6)
# ANCHOR: field-psca
# Squared norm of a vector field, node by node.
squared_norm = pyrucast.field.psca(velocity, velocity)  # one-component field, "psca"
# ANCHOR_END: field-psca
assert squared_norm[0][n[0], "psca"] == 25.0

# ── integral ───────────────────────────────────────────────

_, mesh, fes, n = _plate()
density = _nodal_field(mesh, n, ["f_y"], [[1.0]] * 6)
unit_field = _nodal_field(mesh, n, ["u"], [[1.0]] * 6)
# ANCHOR: measure-integral
# Resultant of a surface force density f_y on a plate (through N_i).
r_y = pyrucast.measure.integral(density, "f_y", fespace=fes)
# Measure of the domain: ∫ 1 dΩ.
area = pyrucast.measure.integral(unit_field, "u", fespace=fes)
# ANCHOR_END: measure-integral
assert abs(area - 2.0) < 1e-12
assert abs(r_y - 2.0) < 1e-12

# ── sums and norms ─────────────────────────────────────────

_, mesh, _, n = _plate()
forces = _nodal_field(mesh, n, ["f_x", "f_y"], [[1.0, 2.0]] * 6)
residual = _nodal_field(mesh, n, ["f_x", "f_y"], [[3.0, 4.0]] * 6)
# ANCHOR: sums
# Resultant of a nodal force field, component by component.
rx = forces.sum("f_x")
ry = forces.sum("f_y")
# Extrema of a named component…
fy_max = forces.max("f_y")
# …or, without an argument, of the whole field, components pooled.
overall = forces.min()
# Norm of the residual, every value: Euclidean by default, the largest |v| with 0.
r = residual.norm()
r_max = residual.norm(0)
# The same norm, restricted to the component f_y.
r_y = residual.norm(components=["f_y"])
# ANCHOR_END: sums
# ANCHOR: measure-xtx
# Squared norm of the residual, for a convergence test.
r2 = pyrucast.measure.xtx(residual)
# The same norm, restricted to the component f_y.
r2_uy = pyrucast.measure.xtx(residual, components=["f_y"])
# ANCHOR_END: measure-xtx
assert rx == 6.0 and ry == 12.0
assert r2 == 6 * 25.0
assert r2_uy == 6 * 16.0
assert fy_max == 2.0
assert overall == 1.0
assert r == math.sqrt(r2) and r_max == 4.0
assert r_y == math.sqrt(r2_uy)

# ── strain measures ────────────────────────────────────────

_, mesh, fes, n = _plate()
# Uniform stretch λ = 1.1 along x: u_x = 0.1·x.
u = _nodal_field(mesh, n, ["u_x", "u_y"], [[0.1 * p.position()[0], 0.0] for p in n])
# ANCHOR: element_field-deformation
# Linearized strain, the default: eps_xx, eps_xy, eps_yy, and in 2-D the
# out-of-plane eps_zz (0 here: the plane displacement leaves z alone).
eps = pyrucast.element_field.deformation(u, fes)
# Finite measures share the call; each has its own prefix.
E = pyrucast.element_field.deformation(u, fes, "green_lagrange")  # E_xx…
F = pyrucast.element_field.deformation(u, fes, "F")  # F_xx, F_xy, F_yx, F_yy, F_zz
H = pyrucast.element_field.deformation(u, fes, "hencky")  # H_xx…
# ANCHOR_END: element_field-deformation
assert abs(eps[0].value(0, 0, "eps_xx") - 0.1) < 1e-12
assert abs(E[0].value(0, 0, "E_xx") - 0.105) < 1e-12
assert F[0].components() == ["F_xx", "F_xy", "F_yx", "F_yy", "F_zz"]
assert F[0].value(0, 0, "F_zz") == 1.0
assert eps[0].value(0, 0, "eps_zz") == 0.0
assert abs(F[0].value(0, 0, "F_xx") - 1.1) < 1e-12
assert abs(H[0].value(0, 0, "H_xx") - math.log(1.1)) < 1e-12

# ── elastic operator ───────────────────────────────────────

_, mesh, fes, n = _plate()
plasticity = pyrucast.model.plasticity_perfect(fes, "plane_stress")
materials = pyrucast.element_field.material_field(
    plasticity, [("E", 200e9), ("nu", 0.0), ("sigma_y", 1e6)]
)
stretch = pyrucast.ElementField(fes, [("eps_xx", 1e-3), "eps_xy", "eps_yy", "eps_zz"])
# ANCHOR: element_field-elastic_stress
# The stress an imposed strain would cause if nothing yielded: D:ε.
sigma = pyrucast.element_field.elastic_stress(plasticity, stretch, materials)
# And back: the elastic strain carrying a stress, D⁻¹:σ.
recovered = pyrucast.element_field.elastic_strain(plasticity, sigma, materials)
# ANCHOR_END: element_field-elastic_stress
assert abs(sigma[0].value(0, 0, "sigma_xx") - 2e8) < 1e-3  # far beyond sigma_y
assert abs(recovered[0].value(0, 0, "eps_xx") - 1e-3) < 1e-15

# ── equivalent stress ──────────────────────────────────────

stresses = pyrucast.ElementField(
    fes, [("sigma_xx", 120e6), "sigma_yy", "sigma_zz", ("sigma_xy", 40e6)]
)
# ANCHOR: element_field-von_mises
# von Mises at each Gauss point, from the stresses the law writes; the model
# says which ones to read (here a plane stress: σzz = 0).
vm = pyrucast.element_field.von_mises(plasticity, stresses)
# Hill's anisotropic form: the coefficients [F, G, H, L, M, N].
hill = pyrucast.element_field.von_mises(
    plasticity, stresses, [0.6, 0.4, 0.5, 1.5, 1.5, 2.0]
)
# ANCHOR_END: element_field-von_mises
# √(σxx² + 3 σxy²) in plane stress.
assert abs(vm[0].value(0, 0, "von_mises") - math.sqrt(120e6**2 + 3 * 40e6**2)) < 1e-3
# G σxx² + H σxx² + 2 N σxy² with σyy = σzz = 0.
expected = math.sqrt((0.4 + 0.5) * 120e6**2 + 2 * 2.0 * 40e6**2)
assert abs(hill[0].value(0, 0, "von_mises") - expected) < 1e-3

# ── principal stresses ─────────────────────────────────────

shear = pyrucast.ElementField(
    fes, ["sigma_xx", "sigma_yy", "sigma_zz", ("sigma_xy", 100e6)]
)
# ANCHOR: element_field-principal_stress
# In pure shear, σxy = 100 MPa, the principal stresses are 100, 0 and -100 MPa.
principal = plasticity.principal_stress(shear)
sigma_1 = principal[0].value(0, 0, "sigma_1")  # the largest
# ANCHOR_END: element_field-principal_stress
assert abs(sigma_1 - 100e6) < 1e-3
assert abs(principal[0].value(0, 0, "sigma_2")) < 1e-3
assert abs(principal[0].value(0, 0, "sigma_3") + 100e6) < 1e-3

# ── cell integral, back to the nodes ───────────────────────

_, mesh, fes, n = _plate()
one = pyrucast.ElementField(fes, [("one", 1.0)])
# ANCHOR: node_field-to_nodes
# One point per cell, at its centroid: where per-cell values live.
centers = pyrucast.FiniteElementSpace(mesh, quadrature="REDUCED")
areas = pyrucast.element_field.cell_integral(one, centers)  # ∫ 1 = the cell's area
# Each node receives the sum over the cells around it.
volumes = pyrucast.node_field.to_nodes(areas, "sum")
# A field that jumps from one cell to the next, read at the nodes: by default,
# the mean of the cells around each node.
points = fes[0].gauss_count
s = pyrucast.ElementField(fes, ["s"], values=[[1.0] * points, [5.0] * points])
at_nodes = s.to_nodes()
# ANCHOR_END: node_field-to_nodes
assert abs(areas[0].value(1, 0, "one") - 1.0) < 1e-12
assert abs(volumes.value(n[1], "one") - 2.0) < 1e-12  # shared by both cells
assert abs(volumes.value(n[0], "one") - 1.0) < 1e-12
assert abs(at_nodes.value(n[1], "s") - 3.0) < 1e-12  # shared: (1 + 5) / 2
assert abs(at_nodes.value(n[2], "s") - 5.0) < 1e-12

# ── contracted products of two tensors ─────────────────────

_, mesh, fes, n = _plate()
a = pyrucast.ElementField(fes, [("A_xx", 1.0), ("A_xy", 2.0), ("A_yy", 3.0)])
b = pyrucast.ElementField(
    fes, [("B_xx", 4.0), ("B_xy", 5.0), ("B_yx", 6.0), ("B_yy", 7.0)]
)
identity = pyrucast.ElementField(
    fes, [("I_xx", 1.0), "I_xy", ("I_yy", 1.0), ("I_zz", 1.0)]
)
# ANCHOR: element_field-tensor_dot
# A = [[1, 2], [2, 3]] is stored symmetric (A_xx, A_xy, A_yy); B = [[4, 5],
# [6, 7]] whole, since it carries B_yx. Their product A·B at each point:
p = pyrucast.element_field.tensor_dot(a, b, "A", "B", "p")
# ANCHOR_END: element_field-tensor_dot
assert p[0].components() == ["p_xx", "p_xy", "p_yx", "p_yy"]
assert p[0].value(0, 0, "p_xy") == 19.0
assert p[0].value(0, 0, "p_yx") == 26.0
# ANCHOR: element_field-tensor_ddot
# A:B at each point, in a single component named after the operator.
ab = pyrucast.element_field.tensor_ddot(a, b, "A", "B")
# The trace of B is B:I, with I the identity.
trace = pyrucast.element_field.tensor_ddot(b, identity, "B", "I")
# ANCHOR_END: element_field-tensor_ddot
assert ab[0].value(0, 0, "tensor_ddot") == 47.0  # 1·4 + 2·5 + 2·6 + 3·7
assert trace[0].value(0, 0, "tensor_ddot") == 11.0  # 4 + 7

# ── the model's B: the input of each law ───────────────────

_, mesh, fes, n = _plate()
solid = pyrucast.model.elasticity(fes, "plane_strain")
coupled = solid | pyrucast.model.heat_conduction(fes)
materials = pyrucast.element_field.material_field_per_sub_model(
    coupled, [[("E", 200e9), ("nu", 0.3)], [("k", 45.0)]]
)
# u_x = 1e-3·x, u_y = 2e-3·y·x, T = 10·x + 5·y on the six nodes.
solution = _nodal_field(
    mesh,
    n,
    ["u_x", "u_y", "T"],
    [
        [1e-3 * x, 2e-3 * y * x, 10 * x + 5 * y]
        for y in (0.0, 1.0)
        for x in (0.0, 1.0, 2.0)
    ],
)
# ANCHOR: element_field-strain
# B: each law gets its own input from one solution — a strain for the solid,
# a temperature gradient for conduction.
eps = coupled.strain(solution, materials)
rest = coupled.initial_state(materials)  # the starting state of both laws
state = coupled.integrate_behavior(rest, eps, materials)  # the laws
f_int = coupled.internal_forces(state, solution, materials)  # Bᵀ: back to the nodes
# ANCHOR_END: element_field-strain
assert [z.components() for z in eps] == [
    ["eps_xx", "eps_xy", "eps_yy", "eps_zz"],
    ["grad_T_x", "grad_T_y"],
]
assert abs(eps[1].value(0, 0, "grad_T_x") - 10.0) < 1e-12
# Linear laws: Bᵀ D B u is the stiffness applied to u, to rounding.
ku = pyrucast.matrix.stiffness(coupled, materials) * solution
for node in n:
    for dual in ("f_x", "f_y", "q"):
        expected = ku.value(node, dual)
        assert abs(f_int.value(node, dual) - expected) <= 1e-9 * (1.0 + abs(expected))


# ── Projection onto another mesh ────────────────────────────────────────────

_, mesh, fes, n = _plate()
temperature = _nodal_field(
    mesh, n, ["T"], [[t] for t in (10.0, 50.0, 90.0, 30.0, 70.0, 100.0)]
)

# ANCHOR: node_field-project
# The temperature of the plate carried to the nodes of another mesh — here in
# another Coords, as a remeshed part — by the shape functions of the plate's
# cells. A node outside the plate gets 0: a patch projects onto a larger mesh.
other = pyrucast.Coords(2)
targets = [other.add_node(p) for p in ([0.5, 0.5], [1.5, 0.25], [3.0, 0.5])]
points = pyrucast.mesh.poi1_from_nodes(targets)
carried = pyrucast.node_field.project(temperature, mesh, points)  # tol=1e-6
# The same, as a method: temperature.project(mesh, points)
# ANCHOR_END: node_field-project
# Bilinear in each cell: the middle of the first is the mean of its corners,
# (10 + 50 + 70 + 30) / 4; in the second, 70 + ¼ (85 − 70) at y = ¼.
assert abs(carried.value(targets[0], "T") - 40.0) < 1e-12
assert abs(carried.value(targets[1], "T") - 73.75) < 1e-12
assert carried.value(targets[2], "T") == 0.0
assert temperature.project(mesh, points).value(targets[1], "T") == carried.value(
    targets[1], "T"
)

# A field at the Gauss points: one value per cell, 1 on the left, 5 on the right.
gauss_count = fes[0].gauss_count
per_cell = pyrucast.ElementField(
    fes, ["s"], values=[[1.0] * gauss_count, [5.0] * gauss_count]
)
# ANCHOR: projection_gauss
# A field at the Gauss points read at points: each point takes the value its
# own cell's Gauss points give there — nothing averaged with the neighbour.
either_side = [other.add_node(p) for p in ([0.9, 0.5], [1.1, 0.5])]
two_points = pyrucast.mesh.poi1_from_nodes(either_side)
read = pyrucast.node_field.project(per_cell, mesh, two_points)
# ANCHOR_END: projection_gauss
assert abs(read.value(either_side[0], "s") - 1.0) < 1e-12
assert abs(read.value(either_side[1], "s") - 5.0) < 1e-12
