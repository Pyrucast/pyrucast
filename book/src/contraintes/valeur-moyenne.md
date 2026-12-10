# Valeur moyenne

## En bref

Impose la **moyenne** d'une inconnue sur un ensemble de nœuds, et rien
d'autre : le déplacement moyen d'une face, sans la tenir plane ; la
température moyenne d'un bord, sans la rendre uniforme. Avec `sense`, une
borne sur la moyenne.

| | |
|---|---|
| opérateur | `pyrucast.model.mean_value(nodes, target, variable, sense="=")` |
| tag | `constraint` et celui de la cible |
| type | contrainte (`label()` : `"Relations"`) |
| support | un maillage de tout type : ses nœuds distincts, toutes zones confondues, une seule relation |

`nodes` est n'importe quel maillage : un bord, une face, une sélection de
points. Chacun de ses nœuds compte **une fois**, même quand plusieurs zones le
partagent. La relation copie les numéros des nœuds : le maillage reste libre
de changer, et le changer ne change rien au modèle.

`target` est le modèle contraint, `variable` l'une de ses inconnues ; une
variable que la cible ne déclare pas est refusée à la construction. Pour
imposer le déplacement moyen d'une face dans deux directions, on compose
`mean_value(face, m, "u_x") | mean_value(face, m, "u_y")`.

## Théorie

Sur les \\(N\\) nœuds \\(n_i\\) de l'ensemble, **une seule** relation,

\\[
\frac{1}{N}\sum_{i=1}^{N} u(n_i) = g \qquad (\text{ou } \ge,\ \le\ g),
\\]

imposée par un seul multiplicateur \\(\lambda\\) (voir
[Contraintes](../contraintes.md)). C'est une [MPC](mpc.md) à \\(N\\) termes de
coefficient \\(1/N\\). Elle apporte une paire de blocs à la raideur :

- le bloc \\(C\\) : une ligne, `(multiplicateur, imposed)`, et \\(N\\)
  colonnes `(n_i, variable)`, toutes de coefficient \\(1/N\\) ;
- le bloc \\(C^{\mathsf T}\\) : sa transposée.

Là où [Dirichlet](dirichlet.md) écrit \\(N\\) relations et fige chaque nœud,
la moyenne n'en écrit qu'une : les \\(N - 1\\) autres combinaisons restent
libres, et l'ensemble se déforme comme la pièce le lui demande.

À la solution, le multiplicateur répartit son effort **à parts égales** :
\\(\lambda / N\\) à chaque nœud, de somme \\(\lambda\\). Pour un déplacement,
\\(\lambda\\) est la résultante de l'effort de la pièce sur la liaison, et la
**réaction** vaut \\(-\lambda / N\\) à chaque nœud.

La moyenne est prise **nœud à nœud**, chaque nœud pesant autant. Ce n'est pas
la moyenne intégrale \\(\frac{1}{|\Gamma|}\int_\Gamma u\\), où un nœud pèse
selon la longueur ou l'aire qui l'entoure : sur un bord maillé régulièrement,
les deux nœuds d'extrémité y pèsent la moitié des autres. Les deux
coïncident quand le champ est uniforme sur l'ensemble, ou linéaire sur un
maillage régulier.

Le nœud multiplicateur est créé à la **position moyenne** des nœuds, dans le
même `Coords` ; `multiplier_mesh()` le donne. La valeur imposée \\(g\\)
s'écrit au chargement, à la composante `imposed` du nœud multiplicateur :
`constraint_rhs_by_index([(0, g)])`, ou `constraint_rhs([(n, g)])` avec
n'importe quel nœud \\(n\\) de l'ensemble, puisqu'ils désignent tous la même
relation. Absente du chargement, la moyenne vaut 0.

## Variables

| | |
|---|---|
| primale | `lambda`, le multiplicateur |
| duale | `imposed`, la ligne de la relation |
| ce qu'elle contraint | `variable`, une inconnue de la cible, dont la duale reçoit la réaction |
| matériau, comportement | aucun |

## Ce qu'elle produit

| | |
|---|---|
| raideur | une paire \\(C\\), \\(C^{\mathsf T}\\) : une ligne, \\(N\\) colonnes |
| masse, géométrique | — |
| tangente | = raideur |
| forces internes | \\(C^{\mathsf T}\lambda\\) sur la duale de la cible, \\(C\\,u\\) sur la ligne `imposed` |
| forces externes | aucune ; la valeur imposée est un chargement |

## Exemple

Une plaque encastrée à gauche, dont le bord droit avance **en moyenne** de
0,01. Les trois nœuds du bord reçoivent la même force ; les deux coins, qui
n'ont qu'une demi-maille au-dessus ou au-dessous d'eux, avancent plus que le
milieu.

```python
{{#include ../../../tests/python/test_doc_contraintes.py:model-mean_value}}
```

## Côté Rust

`Relations::mean_value` (`src/models/mean_value.rs`) construit un
sous-modèle `Relations`, comme [Dirichlet](dirichlet.md) : une relation,
\\(N\\) termes de coefficient \\(1/N\\), un nœud multiplicateur. Ses blocs,
ses forces internes et son second membre sont ceux de toute relation.
