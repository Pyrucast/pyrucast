"""Source of the Python examples of the operator and physics pages.

Covers `algorithmes/solveur.md`, `operateurs/{comportement,construction}.md`,
`thermique.md`, `diffusion.md` and `echanges.md`. An anchor named
`module-function` (`solver-solve`) is the example the generated reference
shows under that function. See `book/src/developper/documentation-et-tests.md`.

**The code lives at module level, not inside test functions**: mdbook does not
strip the indentation of an included excerpt, so a block anchored inside a
function would show up shifted by four spaces. pytest therefore runs this file
at **collection** time; an example that breaks is a collection error, with a
full traceback and a non-zero exit code.
"""

import itertools

import pyrucast


def _barre_thermique(n_elements=2, dim=1):
    """A SEG2 bar, its FE space, and its nodes."""
    c = pyrucast.Coords(dim)
    noeuds = []
    for i in range(n_elements + 1):
        p = [0.0] * dim
        p[0] = i / n_elements
        noeuds.append(c.add_node(p))
    mesh = pyrucast.Mesh(c, "SEG2")
    for a, b in itertools.pairwise(noeuds):
        mesh.unit().add_cell([a, b])
    return c, mesh, pyrucast.FiniteElementSpace(mesh), noeuds


def _modele_dirichlet(fes, noeud):
    """Conduction + one imposed temperature, and the multiplier node."""
    imposed = pyrucast.mesh.poi1_from_nodes([noeud])
    cible = pyrucast.model.heat_conduction(fes)
    appui = pyrucast.model.dirichlet(imposed, cible, "T")
    mult = appui.multiplier_mesh()

    model = cible | appui
    return model, mult, mult.node(0, 0, 0)


def _chargement(mult_mesh, mult_node, valeur=1.0):
    rhs = pyrucast.NodeField(mult_mesh, ["imposed"])
    rhs[0].set_value(mult_node, "imposed", valeur)
    return rhs


def _plaque_2d():
    c = pyrucast.Coords(2)
    n = [c.add_node(p) for p in ([0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0])]
    mesh = pyrucast.Mesh(c, "QUA4")
    mesh.unit().add_cell(n)
    return c, mesh, pyrucast.FiniteElementSpace(mesh), n


# ── Solveur ─────────────────────────────────────────────────────────────────


# ── solve et cache ─────────────────────────────────────────

_, _, fes, noeuds = _barre_thermique()
model, mult_mesh, mult_node = _modele_dirichlet(fes, noeuds[0])
materials = pyrucast.element_field.material_field(model, [("k", 1.0)])
rhs = _chargement(mult_mesh, mult_node, 1.0)
autre_rhs = _chargement(mult_mesh, mult_node, 2.0)
some_node = noeuds[0]
# ANCHOR: solver-solve
K = pyrucast.matrix.stiffness(model, materials)
solution = pyrucast.solver.solve(K, rhs)  # factorizes, then solves
T = solution.value(some_node, "T")

# Later solves on the SAME matrix: the factorization is reused.
sol2 = pyrucast.solver.solve(K, autre_rhs)  # forward and back substitution only
# Factorizes again, without reading or filling the cache.
sol3 = pyrucast.solver.solve(K, autre_rhs, cache=False)
# ANCHOR_END: solver-solve
assert abs(T - 1.0) < 1e-9
assert abs(sol2.value(some_node, "T") - sol3.value(some_node, "T")) < 1e-12

# ── ce que le calcul a fait déborder sur disque ────────────

# ANCHOR: pyrucast-spill_stats
stats = pyrucast.spill_stats()
if stats["threshold"] is None:
    pass  # PYRUCAST_SPILL_DIR absente : rien ne déborde, tout est en RAM
else:
    print(f"{stats['count']} bloc(s), le plus gros {stats['largest'] / 2**30:.1f} Gio")
    print(f"au plus {stats['peak'] / 2**30:.1f} Gio mappés d'un coup")
# ANCHOR_END: pyrucast-spill_stats
assert set(stats) == {"threshold", "count", "largest", "live", "peak"}

# ── solve eliminate ────────────────────────────────────────

_, _, fes, noeuds = _barre_thermique()
model, mult_mesh, mult_node = _modele_dirichlet(fes, noeuds[0])
materials = pyrucast.element_field.material_field(model, [("k", 1.0)])
rhs = _chargement(mult_mesh, mult_node, 1.0)
# ANCHOR: eliminate
K = pyrucast.matrix.stiffness(model, materials)
lagrange = pyrucast.solver.solve(K, rhs)  # système augmenté
condense = pyrucast.solver.solve(K, rhs, relations="eliminate")  # reduced system
# ANCHOR_END: eliminate
assert abs(lagrange.value(noeuds[0], "T") - condense.value(noeuds[0], "T")) < 1e-9

# ── solve check_singular ───────────────────────────────────

_, _, fes, noeuds = _barre_thermique(3)
libre = pyrucast.model.heat_conduction(fes)  # no imposed temperature at all
materials = pyrucast.element_field.material_field(libre, [("k", 1.0)])
# ANCHOR: check_singular
K = pyrucast.matrix.stiffness(libre, materials)
source = pyrucast.NodeField(pyrucast.mesh.poi1_from_nodes([noeuds[-1]]), ["q"])
source[0].set_value(noeuds[-1], "q", 1.0)  # heat enters, and nothing takes it out
try:
    solution = pyrucast.solver.solve(K, source, check_singular=True)
except RuntimeError as erreur:
    message = str(erreur)  # names an unknown left free, and its node
# ANCHOR_END: check_singular
assert "singular to rounding" in message

# ── solve unilateral ───────────────────────────────────────

_, _, fes, noeuds = _barre_thermique()
imposed = pyrucast.mesh.poi1_from_nodes([noeuds[0]])
cible = pyrucast.model.heat_conduction(fes)
butee = pyrucast.model.dirichlet(imposed, cible, "T", sense=">=")
mult = butee.multiplier_mesh()
mult_node = mult.node(0, 0, 0)

model = cible | butee
materials = pyrucast.element_field.material_field(model, [("k", 1.0)])
rhs = _chargement(mult, mult_node, 1.0)
# ANCHOR: unilateral
K = pyrucast.matrix.stiffness(model, materials)  # model with sense=">="
solution = pyrucast.solver.solve(K, rhs)  # the matrix carries the ">="
reaction = solution.value(mult_node, "lambda")  # 0 if the stop is released

# Forcing the old method (refactorization at every step):
sol2 = pyrucast.solver.solve(K, rhs, active_set="refactorize")
# ANCHOR_END: unilateral
assert abs(solution.value(noeuds[0], "T") - sol2.value(noeuds[0], "T")) < 1e-9

# ── Comportement ────────────────────────────────────────────────────────────


# ── step-by-step loop ──────────────────────────────────────

_, _, fes, n = _plaque_2d()
model = pyrucast.model.plasticity_perfect(fes, "plane_stress")
materials = pyrucast.element_field.material_field(
    model, [("E", 210_000.0), ("nu", 0.3), ("sigma_y", 250.0)]
)
u = pyrucast.NodeField(pyrucast.mesh.poi1_from_nodes(n), ["u_x", "u_y"])
nsteps = 2
# ANCHOR: element_field-integrate_behavior
state = pyrucast.element_field.initial_state(
    model, materials
)  # prev: the rest state on the first step
for step in range(1, nsteps + 1):
    # the step's load → Newton loop on u
    eps = pyrucast.element_field.deformation(u, fes)  # ε(B)
    out = pyrucast.element_field.integrate_behavior(model, state, eps, materials)
    # internal forces, residual, correction of u
    state = out  # commit: prev ← VAR1 for the next step
# ANCHOR_END: element_field-integrate_behavior
assert len(state) == 1

# ── beam deformation ───────────────────────────────────────

_, mesh, _, noeuds = _barre_thermique(dim=2)
fes = pyrucast.FiniteElementSpace(mesh, interpolation="MODEL_EMBEDDED")
model = pyrucast.model.timoshenko(fes)
materials = pyrucast.element_field.material_field(
    model,
    [("E", 210_000.0), ("G", 80_000.0), ("A", 1e-2), ("I", 1e-4), ("A_s", 8e-3)],
)
solution = pyrucast.NodeField(
    pyrucast.mesh.poi1_from_nodes(noeuds), ["u_x", "u_y", "r_z"]
)
# ANCHOR: element_field-beam_deformation
# Solution (w, theta) already obtained from the solver.
eps = pyrucast.element_field.beam_deformation(solution, fes, materials)  # (κ, γ)
repos = pyrucast.element_field.initial_state(
    model, materials
)  # the starting state of the law
forces = pyrucast.element_field.integrate_behavior(model, repos, eps, materials)
# forces carries the moment M = E·I·κ and the shear force V = G·A_s·γ.
# ANCHOR_END: element_field-beam_deformation
assert len(forces) == 1

# ── shell deformation ──────────────────────────────────────

_espace = pyrucast.Coords(3)
_c = [_espace.add_node(p) for p in ([0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0])]
_coques = pyrucast.Mesh(_espace, "TRI3")
_coques.unit().add_cell(_c)
fes = pyrucast.FiniteElementSpace(_coques)
model = pyrucast.model.shell(fes, "thick")
materials = pyrucast.element_field.material_field(
    model, [("E", 210_000.0), ("nu", 0.3), ("h", 2e-2)]
)
solution = pyrucast.NodeField(
    pyrucast.mesh.poi1_from_nodes(_c),
    ["u_x", "u_y", "u_z", "r_x", "r_y", "r_z"],
)
# ANCHOR: element_field-shell_deformation
# Solution (six DOFs per node) already obtained from the solver.
eps = pyrucast.element_field.shell_deformation(solution, fes, "thick")
repos = pyrucast.element_field.initial_state(
    model, materials
)  # the starting state of the law
forces = pyrucast.element_field.integrate_behavior(model, repos, eps, materials)
# forces carries the membrane resultants N, the bending ones M, the
# drilling moment M_drill, and — in `thick` — the shear force Q.
# ANCHOR_END: element_field-shell_deformation
assert len(forces) == 1

# ── forces internes ────────────────────────────────────────

_, _, fes, n = _plaque_2d()
model = pyrucast.model.elasticity(fes, "plane_stress")
materials = pyrucast.element_field.material_field(model, [("E", 210.0), ("nu", 0.3)])
support = pyrucast.mesh.poi1_from_nodes(n)
solution = pyrucast.NodeField(support, ["u_x", "u_y"])
f_ext = pyrucast.NodeField(support, ["f_x", "f_y"])
# ANCHOR: node_field-internal_forces
# Solution already obtained from the solver.
eps = pyrucast.element_field.deformation(solution, fes)  # ε = B·u
repos = pyrucast.element_field.initial_state(
    model, materials
)  # the starting state of the law
sig = pyrucast.element_field.integrate_behavior(model, repos, eps, materials)  # σ
f_int = pyrucast.node_field.internal_forces(model, sig, solution, materials)
# The other side of the balance. Elasticity alone has no given term: the field
# comes back empty, and everything external comes from the hand-built loading.
f_ext_modele = pyrucast.node_field.external_forces(model, materials)
residu = f_ext - f_int  # Σ f_ext − Σ f_int
# ANCHOR_END: node_field-internal_forces
assert residu.node_count > 0
assert f_ext_modele.node_count == 0

# ── Building the material field ─────────────────────────────────────────────


def _deux_modeles():
    """Un modèle thermique et un modèle élastique, montés hors de l'ancre."""
    _, _, fes, _ = _plaque_2d()
    return (
        pyrucast.model.heat_conduction(fes),
        pyrucast.model.elasticity(fes, "plane_stress"),
    )


# ── material field ─────────────────────────────────────────

thermique, elastique = _deux_modeles()
# ANCHOR: element_field-material_field
import pyrucast

# Heat: a uniform conductivity.
materials = pyrucast.element_field.material_field(thermique, [("k", 1.0)])

# Elasticity: two properties. Every physics declares the components it
# requires: `material_field` refuses the missing ones.
materials = pyrucast.element_field.material_field(
    elastique, [("E", 210e9), ("nu", 0.3)]
)
# ANCHOR_END: element_field-material_field
assert len(materials) == 1

# ── Thermique ───────────────────────────────────────────────────────────────


# ── orthotrope ─────────────────────────────────────────────

import math

_, _, fes, _ = _plaque_2d()
cos_a, sin_a = math.cos(0.3), math.sin(0.3)
# ANCHOR: orthotrope
model = pyrucast.model.heat_conduction(fes, symmetry="orthotropic")
materials = pyrucast.element_field.material_field(
    model,
    [("k_1", 12.0), ("k_2", 3.0), ("k_3", 12.0), ("V1X", cos_a), ("V1Y", sin_a)],
)
# ANCHOR_END: orthotrope
assert len(materials) == 1

# ── boundary transfer ──────────────────────────────────────

_, _, bord_fes, _ = _barre_thermique()
# ANCHOR: model-boundary_transfer
conduction = pyrucast.model.heat_conduction(bord_fes)
film = pyrucast.model.boundary_transfer(bord_fes, conduction, ["T"])
# ANCHOR_END: model-boundary_transfer
assert film[0].physics() == ["thermal"]

# ── Diffusion ───────────────────────────────────────────────────────────────


# ── fick couple ────────────────────────────────────────────

_, _, fes, _ = _plaque_2d()
# ANCHOR: model-fick
model = pyrucast.model.fick(fes, "H2") | pyrucast.model.heat_conduction(fes)
materials = pyrucast.element_field.material_field(model, [("D_H2", 2.0), ("k", 5.0)])
k = pyrucast.matrix.stiffness(model, materials)

len(model.filter("diffusion"))  # 1
len(model.filter("thermal"))  # 1
# ANCHOR_END: model-fick
assert len(model.filter("diffusion")) == 1
assert len(model.filter("thermal")) == 1


def _plaque_et_bord():
    """A QUA4 plate and the FE space of its left edge."""
    c, _mesh, fes, n = _plaque_2d()
    bord_mesh = pyrucast.Mesh(c, "SEG2")
    bord_mesh.unit().add_cell([n[0], n[3]])
    return fes, pyrucast.FiniteElementSpace(bord_mesh), c, n


# ── radiation ──────────────────────────────────────────────

volume, bord, _, _ = _plaque_et_bord()
# ANCHOR: model-radiation
conduction = pyrucast.model.heat_conduction(volume)
model = conduction | pyrucast.model.radiation(bord, conduction)
materials = pyrucast.element_field.material_field(
    model, [("k", 20.0), ("emis", 0.8), ("T_inf", 300.0)]
)
# ANCHOR_END: model-radiation
assert len(model) == 2


def _deux_corps_en_vis_a_vis():
    """Two abutting plates, and the FE space of their shared face on each side."""
    c = pyrucast.Coords(2)
    g = [c.add_node(p) for p in ([0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0])]
    d = [c.add_node(p) for p in ([1.0, 0.0], [2.0, 0.0], [2.0, 1.0], [1.0, 1.0])]
    mg, md = pyrucast.Mesh(c, "QUA4"), pyrucast.Mesh(c, "QUA4")
    mg.unit().add_cell(g)
    md.unit().add_cell(d)
    fg, fd = pyrucast.Mesh(c, "SEG2"), pyrucast.Mesh(c, "SEG2")
    fg.unit().add_cell([g[1], g[2]])
    fd.unit().add_cell([d[0], d[3]])
    return (
        pyrucast.FiniteElementSpace(mg),
        pyrucast.FiniteElementSpace(md),
        pyrucast.FiniteElementSpace(fg),
        pyrucast.FiniteElementSpace(fd),
    )


# ── interface transfer ─────────────────────────────────────

gauche, droite, face_gauche, face_droite = _deux_corps_en_vis_a_vis()
# ANCHOR: model-interface_transfer
corps = pyrucast.model.fick(gauche, "H2") | pyrucast.model.fick(droite, "H2")
model = corps | pyrucast.model.interface_transfer(
    face_gauche, face_droite, corps, ["c_H2"]
)
materials = pyrucast.element_field.material_field(
    model, [("D_H2", 2.0), ("h_c_H2", 5.0)]
)
# ANCHOR_END: model-interface_transfer
assert len(model) == 3

# ── echanges ───────────────────────────────────────────────

fes, peau, _, _ = _plaque_et_bord()
gauche, droite, face_gauche, face_droite = _deux_corps_en_vis_a_vis()
semelle = peau
# ANCHOR: echanges
# Thermal film: enters the stiffness of the conduction it cools, and
# takes its nature.
conduction = pyrucast.model.heat_conduction(fes)
model = conduction | pyrucast.model.boundary_transfer(peau, conduction, ["T"])
materials = pyrucast.element_field.material_field(
    model, [("k", 5.0), ("h_T", 12.0), ("a_ext_T", 20.0)]
)

# Contact resistance between two meshes.
corps = pyrucast.model.heat_conduction(gauche) | pyrucast.model.heat_conduction(droite)
joint = pyrucast.model.interface_transfer(face_gauche, face_droite, corps, ["T"])

# Elastic foundation: the same law, on displacements.
plaque = pyrucast.model.elasticity(fes, "plane_stress")
appui = pyrucast.model.boundary_transfer(semelle, plaque, ["u_x", "u_y"])

# No kind in argument: each took its target's own.
joint[0].physics()  # ["thermal"]
appui[0].physics()  # ["mechanical"]
# ANCHOR_END: echanges
assert len(model) == 2 and len(joint) == 1 and len(appui) == 1
assert joint[0].physics() == ["thermal"] and appui[0].physics() == ["mechanical"]
