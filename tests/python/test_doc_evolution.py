"""Source of the Python examples of `book/src/evolution.md`.

**The code lives at module level, not inside test functions**: mdbook does not
strip the indentation of an included excerpt, so a block anchored inside a
function would show shifted by four spaces in the book. At module level, the
excerpt is exactly what a user would write.

Consequence: pytest runs this file at **collection** time, and an example that
breaks is a collection error, not a failing test.

The plotting excerpt writes files under short names: the module works in a
temporary directory, and gives the current directory back at the end.

Voir `book/src/developper/documentation-et-tests.md`.
"""

import os
import tempfile

_TMP = tempfile.TemporaryDirectory()
_CWD = os.getcwd()
os.chdir(_TMP.name)

# ── Une courbe ──────────────────────────────────────────────────────────────

# ANCHOR: courbe
import pyrucast

# Une température qui monte de 20 à 120 °C en 10 s, puis reste à 120 °C.
montee = pyrucast.SubEvolution([(0.0, 20.0), (10.0, 120.0), (60.0, 120.0)])
print(montee.interpolate_scalar(2.5))  # 45.0 : la variable absc1, par défaut
print(montee.interpolate_scalar(10.0))  # 120.0 : un échantillon, rendu tel quel
print(montee.abscissas())  # [0.0, 10.0, 60.0]
print(len(montee))  # 3
# ANCHOR_END: courbe

assert montee.interpolate_scalar(2.5) == 45.0
assert montee.interpolate_scalar(10.0) == 120.0
assert montee.abscissas() == [0.0, 10.0, 60.0]
assert len(montee) == 3

# ── Hors plage ──────────────────────────────────────────────────────────────

# ANCHOR: hors_plage
try:
    montee.interpolate_scalar(70.0)  # politique "error", par défaut
except RuntimeError as erreur:
    print(
        erreur
    )  # evolution: abscissa 70 (absc1) is outside the tabulated range [0, 60]
print(montee.interpolate_scalar(70.0, out_of_range="clamp"))  # 120.0
print(montee.interpolate_scalar(-1.0, out_of_range="extrapolate"))  # 10.0

bornee = pyrucast.SubEvolution([(0.0, 20.0), (10.0, 120.0)], out_of_range="clamp")
print(bornee.out_of_range, bornee.interpolate_scalar(70.0))  # clamp 120.0
# ANCHOR_END: hors_plage

try:
    montee.interpolate_scalar(70.0)
    raise AssertionError("70 is out of range")
except RuntimeError as erreur:
    assert "70 (absc1) is outside the tabulated range [0, 60]" in str(erreur)
assert montee.interpolate_scalar(70.0, out_of_range="clamp") == 120.0
assert montee.interpolate_scalar(-1.0, out_of_range="extrapolate") == 10.0
assert (bornee.out_of_range, bornee.interpolate_scalar(70.0)) == ("clamp", 120.0)

# ── Des champs comme valeurs ────────────────────────────────────────────────

# ANCHOR: champ
c = pyrucast.Coords(1)
noeuds = [c.add_node([float(i)]) for i in range(3)]
support = pyrucast.mesh.poi1_from_nodes(noeuds)
froid = pyrucast.NodeField(support, ["T"])
froid.unit().set_uniform("T", 20.0)
chaud = pyrucast.NodeField(support, ["T"])
chaud.unit().set_uniform("T", 120.0)

chauffe = pyrucast.Evolution([(0.0, froid), (10.0, chaud)], abscissa_type="t")
t = chauffe.interpolate_node_field([("t", 2.5)])  # un NodeField, sur le même support
print(t.value(noeuds[0], "T"))  # 45.0
print(chauffe.shared_abscissas())  # [0.0, 10.0]
print(len(chauffe.frames()))  # 2 : les champs tabulés, un par abscisse
# ANCHOR_END: champ

assert t.value(noeuds[0], "T") == 45.0
assert chauffe.shared_abscissas() == [0.0, 10.0]
assert len(chauffe.frames()) == 2

# ANCHOR: partage
chaud.unit().set_uniform("T", 500.0)  # l'évolution partage ses champs…
print(chauffe.interpolate_node_field([("t", 10.0)]).value(noeuds[0], "T"))  # 500.0
fige = pyrucast.Evolution([(0.0, froid), (10.0, chaud * 1.0)], abscissa_type="t")
chaud.unit().set_uniform("T", 120.0)  # …et `* 1.0` fige une valeur
print(fige.interpolate_node_field([("t", 10.0)]).value(noeuds[0], "T"))  # 500.0
# ANCHOR_END: partage

assert chauffe.interpolate_node_field([("t", 10.0)]).value(noeuds[0], "T") == 120.0
assert fige.interpolate_node_field([("t", 10.0)]).value(noeuds[0], "T") == 500.0

# ── Une abscisse à plusieurs variables ──────────────────────────────────────

# ANCHOR: table
# Limite d'élasticité σ_y (MPa) selon la température T et la fraction φ :
# deux valeurs de φ mesurées à 20 °C, trois à 500 °C.
sigma_y = pyrucast.SubEvolution(
    [
        ((20.0, 0.0), 300.0),
        ((20.0, 1.0), 450.0),
        ((500.0, 0.0), 200.0),
        ((500.0, 0.5), 260.0),
        ((500.0, 1.0), 320.0),
    ],
    abscissa_type=("T", "phi"),
    ordinate_type="sigma_y",
)
print(sigma_y.interpolate_scalar([("T", 300.0), ("phi", 0.4)]))  # 292.916…
au_dela = [("T", 600.0), ("phi", 0.4)]  # plus chaud que toutes les mesures
print(sigma_y.interpolate_scalar(au_dela, out_of_range="clamp"))  # 248.0
# ANCHOR_END: table

# The weights of the figure, computed by hand.
_c = (300.0 - 20.0) / (500.0 - 20.0)
_b = 0.4 - 0.5 * _c
_a = 1.0 - _b - _c
assert [round(w, 5) for w in (_a, _b, _c)] == [0.30833, 0.10833, 0.58333]
assert round(0.30833 * 300 + 0.10833 * 450 + 0.58333 * 260, 1) == 292.9
assert (
    abs(
        sigma_y.interpolate_scalar([("phi", 0.4), ("T", 300.0)])
        - (_a * 300.0 + _b * 450.0 + _c * 260.0)
    )
    < 1e-9
)
# Past 500 °C, the nearest point is at 500 °C, between phi = 0 and 0.5.
assert (
    abs(
        sigma_y.interpolate_scalar(au_dela, out_of_range="clamp")
        - (200.0 + (0.4 / 0.5) * (260.0 - 200.0))
    )
    < 1e-9
)

# On a full grid, the reading is the bilinear interpolation.
_grille = pyrucast.SubEvolution(
    [((0.0, 0.0), 1.0), ((0.0, 1.0), 2.0), ((1.0, 0.0), 3.0), ((1.0, 1.0), 5.0)]
)
_x, _y = 0.25, 0.75
_bilineaire = (
    1.0 * (1 - _x) * (1 - _y)
    + 2.0 * (1 - _x) * _y
    + 3.0 * _x * (1 - _y)
    + 5.0 * _x * _y
)
assert abs(_grille.interpolate_scalar((_x, _y)) - _bilineaire) < 1e-12


# Off a grid, a linear function is reproduced exactly.
_lineaire = pyrucast.SubEvolution(
    [((T, phi), 1.0 + 2.0 * T + 3.0 * phi) for T, phi in sigma_y.abscissas()]
)
assert (
    abs(_lineaire.interpolate_scalar((300.0, 0.4)) - (1.0 + 2.0 * 300.0 + 3.0 * 0.4))
    < 1e-9
)

# The order of the variables does not change the result, nor does that of
# the samples.
_echangee = pyrucast.SubEvolution(
    [
        ((phi, T), v)
        for (T, phi), v in zip(sigma_y.abscissas(), [300.0, 450.0, 200.0, 260.0, 320.0])
    ][::-1],
    abscissa_type=("phi", "T"),
)
for _T, _phi in [(300.0, 0.4), (100.0, 0.9), (450.0, 0.25)]:
    _point = [("T", _T), ("phi", _phi)]
    assert _echangee.interpolate_scalar(_point) == sigma_y.interpolate_scalar(_point)

# Off a grid, no extrapolation, and no aligned samples.
try:
    sigma_y.interpolate_scalar(au_dela, out_of_range="extrapolate")
    raise AssertionError("a table that is not a grid is not extrapolated")
except RuntimeError:
    pass
try:
    pyrucast.SubEvolution([((0.0, 0.0), 1.0), ((1.0, 1.0), 2.0)])
    raise AssertionError("aligned samples are refused")
except RuntimeError:
    pass

# At most four variables.
try:
    pyrucast.SubEvolution([((0.0, 0.0, 0.0, 0.0, 0.0), 1.0)])
    raise AssertionError("five variables are refused")
except RuntimeError:
    pass

# ── Types d'abscisse et d'ordonnée ──────────────────────────────────────────

# ANCHOR: types
young = pyrucast.SubEvolution(
    [(20.0, 210e3), (500.0, 170e3)], abscissa_type="T", ordinate_type="E"
)
print(young.abscissa_type(), young.ordinate_type())  # T E
print(sigma_y.abscissa_type())  # ('T', 'phi')
montee_t = montee.rename_abscissa("absc1", "t")  # une copie, renommée
print(montee.abscissa_type(), montee_t.abscissa_type())  # absc1 t
# ANCHOR_END: types

assert (young.abscissa_type(), young.ordinate_type()) == ("T", "E")
assert sigma_y.abscissa_type() == ("T", "phi")
assert (montee.abscissa_type(), montee_t.abscissa_type()) == ("absc1", "t")
try:
    pyrucast.Evolution([(0.0, froid), (10.0, chaud)], ordinate_type="T")
    raise AssertionError("an evolution of fields has no ordinate type")
except RuntimeError:
    pass

# ── Appliquer une courbe à un champ ─────────────────────────────────────────

# ANCHOR: transfert
etat = pyrucast.NodeField(support, ["T", "phi"])
for noeud, (T, phi) in zip(noeuds, [(20.0, 0.0), (260.0, 0.4), (500.0, 1.0)]):
    etat.unit().set_value(noeud, "T", T)
    etat.unit().set_value(noeud, "phi", phi)

E = young.interpolate_node_field(etat[0])  # lit la composante "T", écrit "E"
print(E.components(), E.value(noeuds[1], "E"))  # ['E'] 190000.0
# ANCHOR_END: transfert

assert E.components() == ["E"]
assert E.value(noeuds[1], "E") == 190000.0

# ANCHOR: lois
lois = young | sigma_y  # deux courbes : E(T) et σ_y(T, φ)
materiau = lois.interpolate_node_field(etat)  # chaque nœud, en ses propres T et φ
print(materiau.components())  # ['E', 'sigma_y']
print(materiau.value(noeuds[1], "sigma_y"))  # 302.5
# ANCHOR_END: lois

assert materiau.components() == ["E", "sigma_y"]
# The middle of 20 and 500 °C: half of (500, 0.5), then what gives phi = 0.4.
assert (
    abs(
        materiau.value(noeuds[1], "sigma_y")
        - (0.35 * 300.0 + 0.15 * 450.0 + 0.5 * 260.0)
    )
    < 1e-9
)

# ── Une loi par matériau ────────────────────────────────────────────────────

# ANCHOR: lois_support
plan2 = pyrucast.Coords(2)
p = [plan2.add_node(x) for x in ([0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0])]
acier = pyrucast.Mesh(plan2, "TRI3")
acier.unit().add_cell([p[0], p[1], p[2]])
cuivre = pyrucast.Mesh(plan2, "TRI3")
cuivre.unit().add_cell([p[0], p[2], p[3]])
espace = pyrucast.FiniteElementSpace(acier | cuivre)


def loi(nom, points, sous_espace):
    return pyrucast.SubEvolution(
        points, abscissa_type="T", ordinate_type=nom, support=sous_espace
    )


lois_materiaux = loi("E", [(20.0, 210e3), (320.0, 190e3)], espace[0]) | loi(
    "E", [(20.0, 120e3), (320.0, 100e3)], espace[1]
)
E_170 = lois_materiaux.interpolate_element_field([("T", 170.0)])
print([zone.value(0, 0, "E") for zone in E_170])  # [200000.0, 110000.0]
print(lois_materiaux.interpolate_scalars([("T", 170.0)]))  # [200000.0, 110000.0]
# ANCHOR_END: lois_support

assert [zone.value(0, 0, "E") for zone in E_170] == [200000.0, 110000.0]
assert len(E_170) == 2

# ── Composer des courbes ────────────────────────────────────────────────────

# ANCHOR: composer
zone_a = pyrucast.SubEvolution([(0.0, 1.0), (1.0, 2.0)], out_of_range="clamp")
zone_b = pyrucast.SubEvolution([(0.0, 3.0), (1.0, 4.0)], out_of_range="extrapolate")
deux = zone_a | zone_b
print(deux.interpolate_scalars(0.5))  # [1.5, 3.5] : un flottant par courbe
print(deux.interpolate_scalars(2.0))  # [2.0, 5.0] : chaque courbe suit sa politique
print(deux.interpolate_scalars(2.0, out_of_range="clamp"))  # [2.0, 4.0]
# ANCHOR_END: composer

assert deux.interpolate_scalars(0.5) == [1.5, 3.5]
assert deux.interpolate_scalars(2.0) == [2.0, 5.0]
assert deux.interpolate_scalars(2.0, out_of_range="clamp") == [2.0, 4.0]

# ── Le long d'une ligne ─────────────────────────────────────────────────────

# ANCHOR: evolution-along
# A temperature read along a path of three points: the curve gives the value
# against the distance travelled — 0, 3, then 3 + 4 = 7.
plan = pyrucast.Coords(2)
trajet = [plan.add_node(p) for p in ([0.0, 0.0], [3.0, 0.0], [3.0, 4.0])]
ligne = pyrucast.mesh.poi1_from_nodes(trajet)
releve = pyrucast.NodeField(ligne, ["T"])
for noeud, t in zip(trajet, [20.0, 50.0, 90.0]):
    releve[0].set_value(noeud, "T", t)
le_long = pyrucast.evolution.along(releve, ligne)  # also releve.along(ligne)
print(le_long[0].abscissas())  # [0.0, 3.0, 7.0]
# ANCHOR_END: evolution-along

assert le_long[0].abscissas() == [0.0, 3.0, 7.0]
assert le_long[0].ordinate_type() == "T"
assert releve.along(ligne)[0].interpolate_scalar(5.0) == 70.0

# ── Tracer ──────────────────────────────────────────────────────────────────

# ANCHOR: trace
courbe = pyrucast.Evolution(
    [(0.0, 20.0), (10.0, 120.0)], abscissa_type="t", ordinate_type="T"
)
courbe.plot(save="courbe.svg")  # axes étiquetés "t" et "T"
chauffe.plot(save="chauffe.png", frame=1)  # le champ du pas tabulé n° 1
# ANCHOR_END: trace

assert os.path.getsize("courbe.svg") > 0
assert os.path.getsize("chauffe.png") > 0

os.chdir(_CWD)
