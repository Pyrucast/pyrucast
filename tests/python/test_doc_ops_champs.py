"""Source of the examples of `book/src/operateurs/champs.md`.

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


def _plaque():
    """A plate of two QUA4, its FE space, and its nodes."""
    c = pyrucast.Coords(2)
    n = [
        c.add_node([x, y]) for y in (0.0, 1.0) for x in (0.0, 1.0, 2.0)
    ]  # 0,1,2 en bas ; 3,4,5 en haut
    mesh = pyrucast.Mesh(c, "QUA4")
    mesh.unit().add_cell([n[0], n[1], n[4], n[3]])
    mesh.unit().add_cell([n[1], n[2], n[5], n[4]])
    return c, mesh, pyrucast.FiniteElementSpace(mesh), n


def _champ_nodal(mesh, noeuds, composantes, valeurs, support=None):
    """A `NodeField` on the POI1 zone of the given nodes.

    `support` is handed over as is from one field to the next: two calls to
    `poi1_from_nodes` build two **distinct** supports, and the reductions that
    pair node to node (`xty`) would then return zero.
    """
    support = support or pyrucast.mesh.poi1_from_nodes(noeuds)
    return pyrucast.NodeField(support, composantes, values=valeurs)


# ── Sélection : d'un champ vers un maillage ─────────────────────────────────


# ── select ─────────────────────────────────────────────────

_, mesh, fes, n = _plaque()
temperature = _champ_nodal(
    mesh, n, ["T"], [[t] for t in (10.0, 50.0, 90.0, 30.0, 70.0, 100.0)]
)
sigma = pyrucast.ElementField(fes, [("vm", 300e6)])
# ANCHOR: mesh-select
# Nodes whose temperature lies between 20 and 80 °C (inclusive bounds).
chauds = pyrucast.mesh.select(temperature, ge=20.0, le=80.0)

# Cells whose von Mises stress exceeds a threshold (lower bound alone).
critiques = pyrucast.mesh.select(sigma, ge=250e6, components=["vm"])
# ANCHOR_END: mesh-select
assert chauds.cell_count == 3  # 50, 30, 70
assert critiques.cell_count == 2

# ── Mask: same structure, values rewritten ──────────────────────────────────


# ── mask ───────────────────────────────────────────────────

_, mesh, _, n = _plaque()
champ = _champ_nodal(mesh, n, ["v"], [[v] for v in (-2.0, -1.0, 0.0, 1.0, 2.0, 3.0)])
temperature = _champ_nodal(
    mesh, n, ["T"], [[t] for t in (10.0, 50.0, 90.0, 30.0, 70.0, 100.0)]
)
# ANCHOR: mask
# Resets a field's negative values to zero, component by component.
positif = champ * champ.mask(ge=0.0)

# Sugar: comparisons build a mask directly.
positif = champ * (champ >= 0.0)  # the same thing
chauds = temperature > 80.0  # NodeField 0/1
# ANCHOR_END: mask
assert positif[0][n[0], "v"] == 0.0
assert positif[0][n[5], "v"] == 3.0
assert chauds[0][n[2], "T"] == 1.0

# ── Composantes : filtrer, renommer ─────────────────────────────────────────


# ── filter et rename ───────────────────────────────────────

_, mesh, fes, n = _plaque()
solution = _champ_nodal(mesh, n, ["u_x", "u_y"], [[0.1, 0.2]] * 6)
model = pyrucast.model.elasticity(fes, "plane_stress")
# ANCHOR: filter_rename
# Removes the Lagrange multipliers from a solve result.
u = solution.filter_components(model.primal_vars())

# Renames a component before exporting.
export = u.rename_component("u_x", "DX")
# ANCHOR_END: filter_rename
assert u.components() == ["u_x", "u_y"]
assert export.components() == ["DX", "u_y"]

# ── indexation ─────────────────────────────────────────────

_, mesh, _, n = _plaque()
champ = _champ_nodal(mesh, n, ["u_x", "u_y"], [[0.1, 0.2]] * 6)
node = n[0]
# ANCHOR: indexation
ux = champ["u_x"]  # == filter_components(champ, "u_x")
depl = champ[["u_x", "u_y"]]  # == filter_components(champ, ["u_x", "u_y"])
zone = champ[0]  # inchangé : la zone (SubNodeField)
val = champ[0][node, "u_x"]  # unchanged: the value at the node
# ANCHOR_END: indexation
assert ux.components() == ["u_x"]
assert depl.components() == ["u_x", "u_y"]
assert zone.node_count == 6
assert val == 0.1

# ── alignement de composantes ──────────────────────────────

_, mesh, _, n = _plaque()
u1 = _champ_nodal(mesh, n, ["u_x", "u_y", "u_z"], [[0.1, 0.2, 0.3]] * 6)
u2 = _champ_nodal(mesh, n, ["u_x", "u_y"], [[1.0, 1.0]] * 6)
# ANCHOR: alignement
u = u1[u2.components()]  # u1 cut down to u2's set of components
# ANCHOR_END: alignement
assert u.components() == ["u_x", "u_y"]

# ── Element-wise mathematics ────────────────────────────────────────────────


# ── maths ──────────────────────────────────────────────────

_, mesh, _, n = _plaque()
temperature = _champ_nodal(
    mesh, n, ["T"], [[t] for t in (10.0, 50.0, 90.0, 30.0, 70.0, 100.0)]
)
signal = _champ_nodal(mesh, n, ["s"], [[-1.0], [2.0], [-3.0], [4.0], [-5.0], [6.0]])
# ANCHOR: maths
# Exponential attenuation of a temperature field.
attenue = pyrucast.field.exp(temperature * -0.1)

# Magnitude of a field (combined with scalar field arithmetic).
amplitude = pyrucast.field.abs(signal)
# ANCHOR_END: maths
assert attenue[0][n[0], "T"] > 0.0
assert amplitude[0][n[0], "s"] == 1.0

# ── Reductions to a number ──────────────────────────────────────────────────


# ── xty ────────────────────────────────────────────────────

_, mesh, _, n = _plaque()
support = pyrucast.mesh.poi1_from_nodes(n)
forces = _champ_nodal(mesh, n, ["f_x", "f_y"], [[1.0, 2.0]] * 6, support)
deplacements = _champ_nodal(mesh, n, ["u_x", "u_y"], [[0.5, 0.5]] * 6, support)
# ANCHOR: measure-xty
# Work of the nodal forces along the displacement: each displacement component
# multiplies its force.
travail = pyrucast.measure.xty(deplacements, forces, [("u_x", "f_x"), ("u_y", "f_y")])
# ANCHOR_END: measure-xty
assert travail == 6 * (1.0 * 0.5 + 2.0 * 0.5)

# ── psca ───────────────────────────────────────────────────

_, mesh, _, n = _plaque()
vitesse = _champ_nodal(mesh, n, ["v_x", "v_y"], [[3.0, 4.0]] * 6)
# ANCHOR: field-psca
# Squared norm of a vector field, node by node.
norme2 = pyrucast.field.psca(vitesse, vitesse)  # one-component field, "psca"
# ANCHOR_END: field-psca
assert norme2[0][n[0], "psca"] == 25.0

# ── integral ───────────────────────────────────────────────

_, mesh, fes, n = _plaque()
densite = _champ_nodal(mesh, n, ["f_y"], [[1.0]] * 6)
champ_unite = _champ_nodal(mesh, n, ["u"], [[1.0]] * 6)
# ANCHOR: measure-integral
# Resultant of a surface force density f_y on a plate (through N_i).
r_y = pyrucast.measure.integral(densite, "f_y", fespace=fes)
# Measure of the domain: ∫ 1 dΩ.
aire = pyrucast.measure.integral(champ_unite, "u", fespace=fes)
# ANCHOR_END: measure-integral
assert abs(aire - 2.0) < 1e-12
assert abs(r_y - 2.0) < 1e-12

# ── sommes et normes ───────────────────────────────────────

_, mesh, _, n = _plaque()
forces = _champ_nodal(mesh, n, ["f_x", "f_y"], [[1.0, 2.0]] * 6)
residu = _champ_nodal(mesh, n, ["f_x", "f_y"], [[3.0, 4.0]] * 6)
# ANCHOR: sommes
# Resultant of a nodal force field, component by component.
rx = forces.sum("f_x")
ry = forces.sum("f_y")
# Extrema of a named component…
fy_max = forces.max("f_y")
# …or, without an argument, of the whole field, components pooled.
partout = forces.min()
# Norm of the residual, every value: Euclidean by default, the largest |v| with 0.
r = residu.norm()
r_max = residu.norm(0)
# The same norm, restricted to the component f_y.
r_y = residu.norm(components=["f_y"])
# ANCHOR_END: sommes
# ANCHOR: measure-xtx
# Squared norm of the residual, for a convergence test.
r2 = pyrucast.measure.xtx(residu)
# The same norm, restricted to the component f_y.
r2_uy = pyrucast.measure.xtx(residu, components=["f_y"])
# ANCHOR_END: measure-xtx
assert rx == 6.0 and ry == 12.0
assert r2 == 6 * 25.0
assert r2_uy == 6 * 16.0
assert fy_max == 2.0
assert partout == 1.0
assert r == math.sqrt(r2) and r_max == 4.0
assert r_y == math.sqrt(r2_uy)

# ── mesures de déformation ─────────────────────────────────

_, mesh, fes, n = _plaque()
# Uniform stretch λ = 1.1 along x: u_x = 0.1·x.
u = _champ_nodal(mesh, n, ["u_x", "u_y"], [[0.1 * p.position()[0], 0.0] for p in n])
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

# ── opérateur élastique ────────────────────────────────────

_, mesh, fes, n = _plaque()
plasticite = pyrucast.model.plasticity_perfect(fes, "plane_stress")
materiaux = pyrucast.element_field.material_field(
    plasticite, [("E", 200e9), ("nu", 0.0), ("sigma_y", 1e6)]
)
dilatation = pyrucast.ElementField(
    fes, [("eps_xx", 1e-3), "eps_xy", "eps_yy", "eps_zz"]
)
# ANCHOR: element_field-elastic_stress
# The stress an imposed strain would cause if nothing yielded: D:ε.
sigma = pyrucast.element_field.elastic_stress(plasticite, dilatation, materiaux)
# And back: the elastic strain carrying a stress, D⁻¹:σ.
retour = pyrucast.element_field.elastic_strain(plasticite, sigma, materiaux)
# ANCHOR_END: element_field-elastic_stress
assert abs(sigma[0].value(0, 0, "sigma_xx") - 2e8) < 1e-3  # far beyond sigma_y
assert abs(retour[0].value(0, 0, "eps_xx") - 1e-3) < 1e-15

# ── contrainte équivalente ─────────────────────────────────

contraintes = pyrucast.ElementField(
    fes, [("sigma_xx", 120e6), "sigma_yy", "sigma_zz", ("sigma_xy", 40e6)]
)
# ANCHOR: element_field-von_mises
# von Mises at each Gauss point, from the stresses the law writes; the model
# says which ones to read (here a plane stress: σzz = 0).
vm = pyrucast.element_field.von_mises(plasticite, contraintes)
# Hill's anisotropic form: the coefficients [F, G, H, L, M, N].
hill = pyrucast.element_field.von_mises(
    plasticite, contraintes, [0.6, 0.4, 0.5, 1.5, 1.5, 2.0]
)
# ANCHOR_END: element_field-von_mises
# √(σxx² + 3 σxy²) in plane stress.
assert abs(vm[0].value(0, 0, "von_mises") - math.sqrt(120e6**2 + 3 * 40e6**2)) < 1e-3
# G σxx² + H σxx² + 2 N σxy² with σyy = σzz = 0.
attendu = math.sqrt((0.4 + 0.5) * 120e6**2 + 2 * 2.0 * 40e6**2)
assert abs(hill[0].value(0, 0, "von_mises") - attendu) < 1e-3

# ── principal stresses ─────────────────────────────────────

shear = pyrucast.ElementField(
    fes, ["sigma_xx", "sigma_yy", "sigma_zz", ("sigma_xy", 100e6)]
)
# ANCHOR: element_field-principal_stress
# In pure shear, σxy = 100 MPa, the principal stresses are 100, 0 and -100 MPa.
principal = plasticite.principal_stress(shear)
sigma_1 = principal[0].value(0, 0, "sigma_1")  # the largest
# ANCHOR_END: element_field-principal_stress
assert abs(sigma_1 - 100e6) < 1e-3
assert abs(principal[0].value(0, 0, "sigma_2")) < 1e-3
assert abs(principal[0].value(0, 0, "sigma_3") + 100e6) < 1e-3

# ── intégrale par maille, ramener aux nœuds ────────────────

_, mesh, fes, n = _plaque()
un = pyrucast.ElementField(fes, [("un", 1.0)])
# ANCHOR: node_field-to_nodes
# One point per cell, at its centroid: where per-cell values live.
centres = pyrucast.FiniteElementSpace(mesh, quadrature="REDUCED")
aires = pyrucast.element_field.cell_integral(un, centres)  # ∫ 1 = the cell's area
# Each node receives the sum over the cells around it.
volumes = pyrucast.node_field.to_nodes(aires, "sum")
# A field that jumps from one cell to the next, read at the nodes: by default,
# the mean of the cells around each node.
points = fes[0].gauss_count
s = pyrucast.ElementField(fes, ["s"], values=[[1.0] * points, [5.0] * points])
lu = s.to_nodes()
# ANCHOR_END: node_field-to_nodes
assert abs(aires[0].value(1, 0, "un") - 1.0) < 1e-12
assert abs(volumes.value(n[1], "un") - 2.0) < 1e-12  # shared by both cells
assert abs(volumes.value(n[0], "un") - 1.0) < 1e-12
assert abs(lu.value(n[1], "s") - 3.0) < 1e-12  # shared: (1 + 5) / 2
assert abs(lu.value(n[2], "s") - 5.0) < 1e-12

# ── contracted products of two tensors ─────────────────────

_, mesh, fes, n = _plaque()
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

# ── B du modèle : l'entrée de chaque loi ───────────────────

_, mesh, fes, n = _plaque()
solide = pyrucast.model.elasticity(fes, "plane_strain")
couple = solide | pyrucast.model.heat_conduction(fes)
materiaux = pyrucast.element_field.material_field_per_sub_model(
    couple, [[("E", 200e9), ("nu", 0.3)], [("k", 45.0)]]
)
# u_x = 1e-3·x, u_y = 2e-3·y·x, T = 10·x + 5·y on the six nodes.
solution = _champ_nodal(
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
eps = couple.strain(solution, materiaux)
repos = couple.initial_state(materiaux)  # the starting state of both laws
etat = couple.integrate_behavior(repos, eps, materiaux)  # the laws
f_int = couple.internal_forces(etat, solution, materiaux)  # Bᵀ: back to the nodes
# ANCHOR_END: element_field-strain
assert [z.components() for z in eps] == [
    ["eps_xx", "eps_xy", "eps_yy", "eps_zz"],
    ["grad_T_x", "grad_T_y"],
]
assert abs(eps[1].value(0, 0, "grad_T_x") - 10.0) < 1e-12
# Linear laws: Bᵀ D B u is the stiffness applied to u, to rounding.
ku = pyrucast.matrix.stiffness(couple, materiaux) * solution
for noeud in n:
    for dual in ("f_x", "f_y", "q"):
        attendu = ku.value(noeud, dual)
        assert abs(f_int.value(noeud, dual) - attendu) <= 1e-9 * (1.0 + abs(attendu))


# ── Projection sur un autre maillage ────────────────────────────────────────

_, mesh, fes, n = _plaque()
temperature = _champ_nodal(
    mesh, n, ["T"], [[t] for t in (10.0, 50.0, 90.0, 30.0, 70.0, 100.0)]
)

# ANCHOR: node_field-project
# The temperature of the plate carried to the nodes of another mesh — here in
# another Coords, as a remeshed part — by the shape functions of the plate's
# cells. A node outside the plate gets 0: a patch projects onto a larger mesh.
autre = pyrucast.Coords(2)
cibles = [autre.add_node(p) for p in ([0.5, 0.5], [1.5, 0.25], [3.0, 0.5])]
points = pyrucast.mesh.poi1_from_nodes(cibles)
portee = pyrucast.node_field.project(temperature, mesh, points)  # tol=1e-6
# The same, as a method: temperature.project(mesh, points)
# ANCHOR_END: node_field-project
# Bilinear in each cell: the middle of the first is the mean of its corners,
# (10 + 50 + 70 + 30) / 4; in the second, 70 + ¼ (85 − 70) at y = ¼.
assert abs(portee.value(cibles[0], "T") - 40.0) < 1e-12
assert abs(portee.value(cibles[1], "T") - 73.75) < 1e-12
assert portee.value(cibles[2], "T") == 0.0
assert temperature.project(mesh, points).value(cibles[1], "T") == portee.value(
    cibles[1], "T"
)

# A field at the Gauss points: one value per cell, 1 on the left, 5 on the right.
points_de_gauss = fes[0].gauss_count
par_maille = pyrucast.ElementField(
    fes, ["s"], values=[[1.0] * points_de_gauss, [5.0] * points_de_gauss]
)
# ANCHOR: projection_gauss
# A field at the Gauss points read at points: each point takes the value its
# own cell's Gauss points give there — nothing averaged with the neighbour.
de_part_et_d_autre = [autre.add_node(p) for p in ([0.9, 0.5], [1.1, 0.5])]
deux_points = pyrucast.mesh.poi1_from_nodes(de_part_et_d_autre)
lue = pyrucast.node_field.project(par_maille, mesh, deux_points)
# ANCHOR_END: projection_gauss
assert abs(lue.value(de_part_et_d_autre[0], "s") - 1.0) < 1e-12
assert abs(lue.value(de_part_et_d_autre[1], "s") - 5.0) < 1e-12
