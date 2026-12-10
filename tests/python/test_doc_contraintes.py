"""Source of the Python examples of the `book/src/contraintes*.md` pages.

Voir `book/src/developper/documentation-et-tests.md`.

**The code lives at module level, not inside test functions**: mdbook does not
strip the indentation of an included excerpt, so a block anchored inside a
function would show up shifted by four spaces. pytest therefore runs this file
at **collection** time; an example that breaks is a collection error, with a
full traceback and a non-zero exit code.
"""

import itertools

import pyrucast


def _barre_elastique(n=2, dim=2):
    """A SEG2 bar. In 1-D it has one DOF per node, which is what a
    unilateral system needs: in 2-D, `u_y` would stay free and the matrix
    singular as soon as the stop releases."""
    c = pyrucast.Coords(dim)
    noeuds = [c.add_node([i / n] + [0.0] * (dim - 1)) for i in range(n + 1)]
    mesh = pyrucast.Mesh(c, "SEG2")
    for a, b in itertools.pairwise(noeuds):
        mesh.unit().add_cell([a, b])
    fes = pyrucast.FiniteElementSpace(mesh)
    return c, mesh, fes, noeuds


# ── A constraint's sense: the unilateral stop ───────────────────────────────


# ── butee ──────────────────────────────────────────────────

_, _, fes, noeuds = _barre_elastique()
imposed = pyrucast.mesh.poi1_from_nodes([noeuds[-1]])
# ANCHOR: butee
barre = pyrucast.model.truss(fes)
butee = pyrucast.model.dirichlet(imposed, barre, "u_x", sense=">=")
# ANCHOR_END: butee
assert len(butee) == 1

# ── solve unilateral ───────────────────────────────────────

_, _, fes, noeuds = _barre_elastique(dim=1)
# Bar clamped on the left (equality) and stopped on the right (u_x ≥ 0): both
# are needed, a model held by its stop alone does not converge.
gauche = pyrucast.mesh.poi1_from_nodes([noeuds[0]])
droite = pyrucast.mesh.poi1_from_nodes([noeuds[-1]])
barre = pyrucast.model.truss(fes)
encastrement = pyrucast.model.dirichlet(gauche, barre, "u_x")
butee = pyrucast.model.dirichlet(droite, barre, "u_x", sense=">=")
model = barre | encastrement | butee
materials = pyrucast.element_field.material_field(
    model, [("E", 210_000.0), ("A", 1e-2)]
)
k = pyrucast.matrix.stiffness(model, materials)
# `constraint_rhs` is called on **one** constraint, not on the whole model:
# each brings its share of the loading.
rhs = encastrement.constraint_rhs([(noeuds[0], 0.0)]) | butee.constraint_rhs(
    [(noeuds[-1], 0.0)]
)
# ANCHOR: solve_inequalities
# La matrice sait quelles relations sont des inégalités : `solve` lance l'ensemble actif.
solution = pyrucast.solver.solve(k, rhs)  # active_set, max_iter, tol
# ANCHOR_END: solve_inequalities
assert solution.node_count > 0

# ── Loading of a constraint ─────────────────────────────────────────────────


# ── constraint rhs ─────────────────────────────────────────

_, _, fes, noeuds = _barre_elastique()
imposed = pyrucast.mesh.poi1_from_nodes([noeuds[0]])
conduction = pyrucast.model.heat_conduction(fes)
dual = conduction.dual_of("T")
dirichlet = pyrucast.model.dirichlet(imposed, conduction, "T")
autre = pyrucast.mesh.poi1_from_nodes([noeuds[-1]])
mpc = pyrucast.model.mpc(
    [(autre, "T", 1.0), (imposed, "T", -1.0)],
    conduction,
)
noeud_contraint, u_d = noeuds[0], 1.0
noeud_terme, g = noeuds[-1], 0.5
# ANCHOR: constraint_rhs
rhs = dirichlet.constraint_rhs([(noeud_contraint, u_d)])
rhs = mpc.constraint_rhs([(noeud_terme, g)])
# ANCHOR_END: constraint_rhs
assert rhs.node_count > 0

# ── constraint rhs by index ────────────────────────────────

_, _, fes, noeuds = _barre_elastique()
imposed = pyrucast.mesh.poi1_from_nodes([noeuds[0]])
autre = pyrucast.mesh.poi1_from_nodes([noeuds[-1]])
dual = pyrucast.model.heat_conduction(fes).dual_of("T")
mpc = pyrucast.model.mpc(
    [(autre, "T", 1.0), (imposed, "T", -1.0)],
    conduction,
)
index_relation, g = 0, 1.0
# ANCHOR: constraint_rhs_by_index
rhs = mpc.constraint_rhs_by_index([(index_relation, g)])
# ANCHOR_END: constraint_rhs_by_index
assert rhs.node_count > 0

# ── Node-to-surface contact ─────────────────────────────────────────────────


def _deux_blocs(N=2):
    """Two QUA4 blocks stacked, one above the other with a gap."""
    c = pyrucast.Coords(2)

    def idx(i, j):
        return i + j * (N + 1)

    bottom = [c.add_node([i / N, j / N]) for j in range(N + 1) for i in range(N + 1)]
    top = [c.add_node([i / N, 1.0 + j / N]) for j in range(N + 1) for i in range(N + 1)]
    bas, haut = pyrucast.Mesh(c, "QUA4"), pyrucast.Mesh(c, "QUA4")
    for j in range(N):
        for i in range(N):
            bas.unit().add_cell(
                [
                    bottom[idx(i, j)],
                    bottom[idx(i + 1, j)],
                    bottom[idx(i + 1, j + 1)],
                    bottom[idx(i, j + 1)],
                ]
            )
            haut.unit().add_cell(
                [
                    top[idx(i, j)],
                    top[idx(i + 1, j)],
                    top[idx(i + 1, j + 1)],
                    top[idx(i, j + 1)],
                ]
            )
    return c, bas, haut, bottom, top, idx, N


def _bloquer(target, noeuds, var):
    imposed = pyrucast.mesh.poi1_from_nodes(noeuds)
    return pyrucast.model.dirichlet(imposed, target, var)


# ── contact ────────────────────────────────────────────────

c, bas, haut, bottom, top, idx, N = _deux_blocs()
fes = pyrucast.FiniteElementSpace(bas | haut)
# Block u_x everywhere and u_y under the lower block: without those supports
# the system is free in translation and the active set starts to cycle.
elasticite = pyrucast.model.elasticity(fes, "plane_stress")
appuis = _bloquer(elasticite, bottom + top, "u_x") | _bloquer(
    elasticite, [bottom[idx(i, 0)] for i in range(N + 1)], "u_y"
)
edge = pyrucast.Mesh(c, "SEG2")
for i in range(N):
    edge.unit().add_cell([top[idx(i, N)], top[idx(i + 1, N)]])
edge_fes = pyrucast.FiniteElementSpace(edge)
S = 1.0
# ANCHOR: model-contact
# Master: the top edge of the lower block, run along −x (normal +y, toward the slave).
master = pyrucast.Mesh(c, "SEG2")
for i in reversed(range(N)):
    master.unit().add_cell([bottom[idx(i + 1, N)], bottom[idx(i, N)]])
# Slave: the nodes of the bottom edge of the upper block.
slave = pyrucast.mesh.poi1_from_nodes([top[idx(i, 0)] for i in range(N + 1)])

contact = pyrucast.model.contact(slave, master, elasticite)
# The pressure on the top edge is a term of the model, as the contact is.
charge = pyrucast.model.flux(edge_fes, elasticite, "f_y")
model = elasticite | appuis | contact | charge
materials = pyrucast.element_field.material_field(
    model, [("E", 210.0), ("nu", 0.0), ("phi_f_y", -S)]
)

# The pressure, and the gap the contact carries.
rhs = pyrucast.node_field.external_forces(model, materials)
solution = pyrucast.solver.solve(pyrucast.matrix.stiffness(model, materials), rhs)
# ANCHOR_END: model-contact
assert solution.node_count > 0


# ── The contact's geometric right-hand side ─────────────────────────────────

# ANCHOR: contact_rhs
# Le jeu est un chargement que porte le contact : seul, `external_forces` rend
# −g0 à chacun de ses nœuds multiplicateurs ; ici 0, les blocs se touchant.
gaps = pyrucast.node_field.external_forces(contact, materials)
mult_mesh = contact.multiplier_mesh()
for r in range(N + 1):
    assert gaps.value(mult_mesh.node(0, r, 0), "imposed") == 0.0
# ANCHOR_END: contact_rhs

# ── Updating the contact to a displaced configuration ───────────────────────

# ANCHOR: model-update_contact
# The upper block slid a quarter to the right: each slave node is paired
# again at its displaced position; the multipliers stay the same.
glisse = pyrucast.NodeField(pyrucast.mesh.poi1_from_nodes(top), ["u_x", "u_y"])
for n in top:
    glisse[0].set_value(n, "u_x", 0.25)
nouveau = contact.update_contact(glisse)  # or pyrucast.model.update_contact(…)
assert nouveau.multiplier_mesh().node(0, 0, 0).id == mult_mesh.node(0, 0, 0).id
# ANCHOR_END: model-update_contact


# ── Dirichlet: the complete example ─────────────────────────────────────────

# ANCHOR: model-dirichlet
import pyrucast

# 1) Mesh and finite-element space
c = pyrucast.Coords(dim=1)
nodes = [c.add_node([i / 4.0]) for i in range(5)]
mesh = pyrucast.Mesh(c, "SEG2")
for i in range(4):
    mesh.unit().add_cell([nodes[i], nodes[i + 1]])
fes = pyrucast.FiniteElementSpace(mesh)

# 2) The two supports; each creates its multiplier node next to the imposed node.
imposed_left = pyrucast.mesh.poi1_from_nodes([nodes[0]])
imposed_right = pyrucast.mesh.poi1_from_nodes([nodes[-1]])
conduction = pyrucast.model.heat_conduction(fes)
left = pyrucast.model.dirichlet(imposed_left, conduction, "T")
right = pyrucast.model.dirichlet(imposed_right, conduction, "T")
mult_left = left.multiplier_mesh().node(0, 0, 0)
mult_right = right.multiplier_mesh().node(0, 0, 0)

# 3) The model: the conduction and the two supports.
model = conduction | left | right
materials = pyrucast.element_field.material_field(model, [("k", 1.0)])

# 4) Loading: `constraint_rhs` names each relation by its imposed node and
#    writes the value at the `imposed` component of its multiplier node.
#    The two are joined by `|`.
rhs = left.constraint_rhs([(nodes[0], 0.0)]) | right.constraint_rhs([(nodes[-1], 1.0)])

# 5) Assembly and solve.
K = pyrucast.matrix.stiffness(model, materials)
solution = pyrucast.solver.solve(K, rhs)
assert abs(solution.value(nodes[2], "T") - 0.5) < 1e-10  # T in the middle
assert abs(solution.value(mult_left, "lambda") - 1.0) < 1e-10  # the flux on the left
# ANCHOR_END: model-dirichlet


# ── MPC: the complete example ───────────────────────────────────────────────

# ANCHOR: model-mpc
import pyrucast

c = pyrucast.Coords(dim=1)
nodes = [c.add_node([i / 4.0]) for i in range(5)]
mesh = pyrucast.Mesh(c, "SEG2")
for i in range(4):
    mesh.unit().add_cell([nodes[i], nodes[i + 1]])
fes = pyrucast.FiniteElementSpace(mesh)

base = pyrucast.model.heat_conduction(fes)
dual = base.dual_of("T")  # "q"

# Dirichlet T(0) = 0.
imposed0 = pyrucast.mesh.poi1_from_nodes([nodes[0]])
dirichlet = pyrucast.model.dirichlet(imposed0, base, "T")

# MPC 1·T(dernier) − 1·T(0) = 1.
mesh_last = pyrucast.mesh.poi1_from_nodes([nodes[-1]])
mesh_first = pyrucast.mesh.poi1_from_nodes([nodes[0]])
mpc = pyrucast.model.mpc(
    [(mesh_last, "T", 1.0), (mesh_first, "T", -1.0)],
    base,
)

model = base | dirichlet | mpc
materials = pyrucast.element_field.material_field(model, [("k", 1.0)])

# Loading: the imposed value of the Dirichlet, and the right-hand side g of the
# MPC. `constraint_rhs` names each relation by a node (the imposed node for the
# Dirichlet, a node of a term for the MPC) and finds its multiplier node; the
# component is `imposed` for both. The two are joined by `|`.
rhs = dirichlet.constraint_rhs([(nodes[0], 0.0)]) | mpc.constraint_rhs(
    [(nodes[-1], 1.0)]
)

solution = pyrucast.solver.solve(pyrucast.matrix.stiffness(model, materials), rhs)
assert abs(solution.value(nodes[2], "T") - 0.5) < 1e-10
# ANCHOR_END: model-mpc


# ── Embedded: the complete example ──────────────────────────────────────────

# ANCHOR: model-embedded
import pyrucast

corners = [
    [0, 0, 0],
    [1, 0, 0],
    [1, 1, 0],
    [0, 1, 0],
    [0, 0, 1],
    [1, 0, 1],
    [1, 1, 1],
    [0, 1, 1],
]
field = lambda c: 1.0 + 2.0 * c[0] + 3.0 * c[1] + 4.0 * c[2]

c = pyrucast.Coords(dim=3)
corner_nodes = [c.add_node(x) for x in corners]

host = pyrucast.Mesh(c, "HEX8")
host.unit().add_cell(corner_nodes)
fes = pyrucast.FiniteElementSpace(host)
base = pyrucast.model.heat_conduction(fes)

# The corners held at the linear field (Dirichlet).
corner_mesh = pyrucast.mesh.poi1_from_nodes(corner_nodes)
dirichlet = pyrucast.model.dirichlet(corner_mesh, base, "T")

# The immersed node, tied to the host.
p = c.add_node([0.3, 0.6, 0.2])
bar = pyrucast.mesh.poi1_from_nodes([p])
embedded = pyrucast.model.embedded(bar, host, base, ["T"])
emb_mult = embedded.multiplier_mesh().node(0, 0, 0)

model = base | dirichlet | embedded
materials = pyrucast.element_field.material_field(model, [("k", 1.0)])

# Loading: the field's value at each corner, g = 0 (the tie) at the immersed node.
rhs = dirichlet.constraint_rhs([(n, field(x)) for n, x in zip(corner_nodes, corners)])
rhs = rhs | embedded.constraint_rhs([(p, 0.0)])

solution = pyrucast.solver.solve(pyrucast.matrix.stiffness(model, materials), rhs)
assert abs(solution.value(p, "T") - field([0.3, 0.6, 0.2])) < 1e-9  # 4.2
# ANCHOR_END: model-embedded


# ── Mean value: the complete example ────────────────────────────────────────

# ANCHOR: model-mean_value
import pyrucast

# 1) A plate of 4 × 2 QUA4 cells, its left and right edges.
c = pyrucast.Coords(dim=2)
grid = [[c.add_node([float(i), float(j)]) for i in range(5)] for j in range(3)]
plate = pyrucast.Mesh(c, "QUA4")
for j in range(2):
    for i in range(4):
        plate.unit().add_cell(
            [grid[j][i], grid[j][i + 1], grid[j + 1][i + 1], grid[j + 1][i]]
        )
left = pyrucast.mesh.poi1_from_nodes([row[0] for row in grid])
right_nodes = [row[-1] for row in grid]
right = pyrucast.mesh.poi1_from_nodes(right_nodes)

# 2) Clamped on the left; on the right, the mean of u_x, and nothing else.
solid = pyrucast.model.elasticity(pyrucast.FiniteElementSpace(plate), "plane_stress")
clamp = pyrucast.model.dirichlet(left, solid, "u_x") | pyrucast.model.dirichlet(
    left, solid, "u_y"
)
mean = pyrucast.model.mean_value(right, solid, "u_x")
model = solid | clamp | mean
materials = pyrucast.element_field.material_field(model, [("E", 1.0), ("nu", 0.3)])

# 3) The mean is 0.01. Its one relation has index 0; any node of the edge
#    names it as well: mean.constraint_rhs([(right_nodes[0], 0.01)]).
rhs = mean.constraint_rhs_by_index([(0, 0.01)])
solution = pyrucast.solver.solve(pyrucast.matrix.stiffness(model, materials), rhs)

# u_x along the edge: 0.01074, 0.00853, 0.01074. The mean is imposed, the
# edge does not stay straight: the corners move further than the middle.
u = [solution.value(n, "u_x") for n in right_nodes]
assert abs(sum(u) / len(u) - 0.01) < 1e-12
assert abs(u[0] - 0.01074) < 1e-5 and abs(u[1] - 0.00853) < 1e-5
# ANCHOR_END: model-mean_value
