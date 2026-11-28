# Évolution (Evolution/SubEvolution)

Une **évolution** associe des **valeurs** à des **abscisses** et **interpole
linéairement** entre elles. L'abscisse est souvent le temps, mais pas
forcément : une température, une déformation, ou plusieurs variables à la fois.
Les valeurs d'une courbe sont toutes des nombres (une **loi**), toutes des
[champs aux nœuds](node-field.md) ou toutes des
[champs aux points de Gauss](element-field.md).

C'est un [agrégat](aggregate.md) :

- une **`SubEvolution`** est une courbe : la liste de ses abscisses et la liste
  des valeurs en regard ;
- une **`Evolution`** réunit des `SubEvolution`, comme un `NodeField` réunit
  ses zones. L'interpoler interpole chaque courbe et met bout à bout les
  résultats : une **liste de flottants**, un `NodeField` ou un `ElementField`.

## Une courbe

`SubEvolution(échantillons)` prend une liste de couples `(abscisse, valeur)`.
Les échantillons sont triés à la construction ; deux à la même abscisse sont
refusés. Entre deux échantillons `x₀ ≤ x ≤ x₁`, la valeur est
`v₀ + (v₁ − v₀)·(x − x₀)/(x₁ − x₀)` ; sur un échantillon, c'est sa valeur.

```python
{{#include ../../tests/python/test_doc_evolution.py:courbe}}
```

## Des variables nommées

Chaque variable d'une courbe a un **nom**, et c'est par ce nom que la courbe
lit sa valeur. Sans nom donné, les variables s'appellent `absc1`, `absc2`, …
Une loi nomme aussi ce qu'elle donne, son **ordonnée** : `"value"` à défaut.

- `abscissa_type` donne le nom de la variable (`"T"`, `"t"`), ou un tuple de
  noms pour une table (`("T", "phi")`), un par variable ;
- `ordinate_type` donne le nom de la valeur (`"E"`), pour une loi seulement :
  un champ nomme déjà ses valeurs par ses composantes, et donner une ordonnée à
  une évolution de champs est une erreur.

Ils se donnent à la construction et se lisent par `abscissa_type()` et
`ordinate_type()` ; ceux d'une `Evolution` sont ceux de sa première courbe.
`rename_abscissa(ancien, nouveau)` rend une copie renommée, la courbe d'origine
gardant ses noms.

```python
{{#include ../../tests/python/test_doc_evolution.py:types}}
```

On interpole en donnant à chaque variable sa valeur, sous l'une de ces formes :

- une liste de couples `(nom, valeur)` : `[("T", 170.0), ("t", 2.0)]`. Chaque
  courbe y lit ses propres variables et ignore les autres ; l'ordre de la liste
  n'a pas d'importance ;
- un nombre seul, qui est la valeur de `absc1` ;
- un tuple de nombres, qui sont les valeurs de `absc1`, `absc2`, … ;
- un champ, dont chaque nœud ou point de Gauss donne ses propres valeurs (voir
  [Appliquer une courbe à un champ](#appliquer-une-courbe-à-un-champ)).

Le nombre seul et le tuple ne vont qu'aux noms par défaut : une courbe dont la
variable s'appelle `"T"` les refuse, avec un message qui nomme ce qu'elle lit et
ce qu'on lui donne.

## Trois interpolations

Le genre du résultat nomme la fonction :

| Fonction | Rend | Prend |
|---|---|---|
| `interpolate_scalar` / `interpolate_scalars` | un flottant / une liste de flottants, un par courbe | des valeurs nommées |
| `interpolate_node_field` | un champ aux nœuds | des valeurs nommées, ou un champ aux nœuds |
| `interpolate_element_field` | un champ aux points de Gauss | des valeurs nommées, ou un champ aux points de Gauss |

`interpolate_scalar` est celle de la `SubEvolution`, `interpolate_scalars` celle
de l'`Evolution` ; les deux autres portent le même nom sur les deux.

## Hors plage

Une abscisse en dehors de la plage tabulée suit la **politique hors plage** de
la courbe :

| Politique | Hors plage |
|---|---|
| `"error"` (par défaut) | lève une erreur |
| `"clamp"` | rend la valeur de l'extrémité la plus proche |
| `"extrapolate"` | prolonge le premier ou le dernier segment |

La politique se donne à la construction (`out_of_range="clamp"`), se lit par
`courbe.out_of_range`, et s'impose pour un seul appel :
`interpolate_scalar(x, out_of_range="clamp")`.

```python
{{#include ../../tests/python/test_doc_evolution.py:hors_plage}}
```

## Des champs comme valeurs

`Evolution([(t₀, champ₀), (t₁, champ₁), …])` prend un champ entier par
abscisse, un `NodeField` ou un `ElementField`. Elle en fait une courbe par
zone : les zones de tous les champs sont rangées par support et par
composantes, dans l'ordre où elles apparaissent, et chaque groupe devient une
courbe, tabulée aux abscisses des champs qui le portent. Toutes les valeurs
d'une courbe ont donc le même support et les mêmes composantes ; d'une courbe à
l'autre, ils changent. Une zone peut apparaître ou disparaître à n'importe quel
pas : hors des abscisses de sa courbe, la politique hors plage s'applique. Un
chargement qui ne commence qu'à t = 1 se donne donc à zéro dès le premier pas :
en `"error"`, sa courbe refuserait les instants d'avant, et en `"clamp"`, elle
l'appliquerait en avance. Le champ interpolé est posé sur le même support que
les champs d'origine : il se combine avec eux zone à zone.

`shared_abscissas()` rend les abscisses quand toutes les courbes ont les
mêmes, et refuse sinon ; `frames()` rend alors les champs tabulés, un par
abscisse.

```python
{{#include ../../tests/python/test_doc_evolution.py:champ}}
```

L'évolution **partage** les champs qu'on lui donne, elle ne les copie pas :
modifier un champ ensuite modifie l'évolution, et `frames()` rend ces champs
eux-mêmes. Pour figer une valeur, on passe `champ * 1.0`, un champ neuf.

```python
{{#include ../../tests/python/test_doc_evolution.py:partage}}
```

## Une abscisse à plusieurs variables

Une abscisse peut être un **tuple** de deux à quatre nombres : la courbe
devient une **table**. Chaque échantillon est alors `((T, φ), valeur)`, et
`interpolate_scalar([("T", 300.0), ("phi", 0.4)])` rend la valeur en ce point.

```python
{{#include ../../tests/python/test_doc_evolution.py:table}}
```

La table se lit **variable après variable**. Les échantillons sont rangés par
leur première variable : ici, un groupe à 20 °C (φ = 0 et 1), un autre à
500 °C (φ = 0, 0,5 et 1). Chaque groupe est une courbe le long de la variable
suivante. En `(300, 0,4)` :

```text
   φ
   1  ● 450                               ● 320
      │                                   │
 0,5  │                                   ● 260
 0,4  ◆ 360 ─────────────── ★ ─────────── ◆ 248
      │                   294,7           │
   0  ● 300                               ● 200
      └────────────────────┬──────────────┴───── T
      20                  300            500

  ●  échantillons de la table
  ◆  étape 1 : chaque groupe est lu le long de φ, en φ = 0,4
  ★  étape 2 : les deux résultats sont pesés le long de T, en T = 300
```

1. On cherche les deux groupes qui encadrent `T = 300` : 20 °C et 500 °C.
2. Chacun est interpolé le long de φ en `0,4` : entre 300 et 450 à 20 °C, ce
   qui donne 360 ; entre 200 et 260 à 500 °C (φ de 0 à 0,5), ce qui donne 248.
3. On interpole entre ces deux résultats le long de T :
   `t = (300 − 20)/(500 − 20) ≈ 0,583`, et `360 + 0,583 × (248 − 360) ≈ 294,7`.

Pour deux variables, avec `T_a ≤ T ≤ T_b` les groupes encadrants et `f_a`,
`f_b` leurs courbes en φ :

\\[
f(T, \varphi) = (1-t)\\, f_a(\varphi) + t\\, f_b(\varphi),
\qquad t = \frac{T - T_a}{T_b - T_a}.
\\]

Avec trois ou quatre variables, chaque groupe se lit de la même façon le long
de la variable suivante. Ce que cela donne :

- les groupes **n'ont pas à partager leurs abscisses** : la table ci-dessus
  mesure deux valeurs de φ à 20 °C et trois à 500 °C ;
- sur une **grille complète**, le résultat est l'interpolation
  **multilinéaire** (bilinéaire pour deux variables). Une fonction linéaire en
  chaque variable séparément, comme `a + bT + cφ + dTφ`, est retrouvée
  exactement, grille complète ou non ;
- un groupe où la variable suivante ne prend **qu'une valeur** est **constant**
  le long d'elle : une propriété mesurée pour une seule valeur de φ à une
  température donnée ne dépend pas de φ à cette température ;
- l'**ordre des variables de la table** compte : la première range les
  groupes, et c'est le long d'elle que se fait le dernier mélange. Sur une
  table dont les groupes ne partagent pas leurs abscisses, échanger l'ordre des
  variables change le résultat. L'ordre des valeurs données à l'interpolation,
  lui, ne compte pas : elles sont lues par nom ;
- hors de la plage d'une variable, la politique hors plage s'applique à cette
  variable, dans le groupe où elle est lue.

`abscissas()` rend les abscisses triées : des nombres pour une courbe, des
tuples pour une table, rangés par première variable puis par la suivante.

## Appliquer une courbe à un champ

Une loi s'applique à un **champ** comme `cos` : `interpolate_node_field` ou
`interpolate_element_field` reçoit un champ, et rend un champ sur le même
support, dont chaque nœud ou point de Gauss est la loi évaluée en ses propres
valeurs.

- La loi lit les composantes **nommées comme ses variables**. Si le champ n'a
  pas l'une d'elles, c'est une erreur, qui nomme ce que la loi lit et ce que le
  champ porte.
- Elle écrit **une** composante, nommée d'après son ordonnée.
- La politique hors plage s'applique point par point.

```python
{{#include ../../tests/python/test_doc_evolution.py:transfert}}
```

Une `Evolution` applique **toutes ses lois** : `k` lois donnent un champ à `k`
composantes, chacune lisant ses propres variables. Deux lois qui écriraient la
même composante au même endroit sont refusées. C'est ainsi qu'on calcule des
propriétés matériau qui dépendent de l'état, par exemple `E(T)` et `σ_y(T, φ)`
aux points de Gauss en un seul appel.

```python
{{#include ../../tests/python/test_doc_evolution.py:lois}}
```

Une évolution de champs ne s'applique pas à un champ : elle s'interpole en
valeurs nommées.

## Où s'applique une loi

Une loi peut porter un **support** : le sous-espace d'éléments finis aux points
de Gauss duquel elle s'applique (`support=sous_espace` pour une
`SubEvolution`). `Evolution(points, support=espace)` pose la loi une fois sur
chacun des sous-espaces de `espace` ; avec `modèle.fespace()`, chaque matériau
reçoit ainsi sa propre loi. Une loi sans support s'applique partout où on lui
donne une zone.

`interpolate_element_field` rend **une zone par support, qui porte une
composante par loi qui s'y applique** :

| Entrée | Valeurs de la courbe | Support | Résultat |
|---|---|---|---|
| valeurs nommées | nombres | un sous-espace S | une zone constante sur S |
| valeurs nommées | nombres | aucun | refusé : rien ne dit où poser la loi |
| valeurs nommées | champs | — | la valeur interpolée, sur le support de ses champs |
| champ | nombres | un sous-espace S | sur la zone d'entrée posée sur S |
| champ | nombres | aucun | sur chaque zone d'entrée |
| champ | champs | — | refusé |

Avec un champ en entrée, une zone sur laquelle aucune loi ne s'applique
n'apparaît pas dans le résultat, et une loi dont le support ne porte aucune
zone d'entrée est refusée. Une zone d'entrée doit porter toutes les variables
des lois qui s'y appliquent : une entrée répartie sur plusieurs zones d'un même
sous-espace se fusionne d'abord, par `element_field.consolidate`. Une loi qui a
un support ne donne pas de champ aux nœuds, qui n'ont pas de points de Gauss.
`interpolate_scalars` ignore les supports : un flottant par courbe.

```python
{{#include ../../tests/python/test_doc_evolution.py:lois_support}}
```

## Composer des courbes

`|` réunit des `SubEvolution` en une `Evolution`. Toutes portent le même genre
de valeur : des nombres, ou des champs aux nœuds, ou des champs aux points de
Gauss. `evolution[i]` rend la courbe `i`.

La politique hors plage appartient à chaque courbe : une `Evolution` n'en a
pas. Interpolée, chacune de ses courbes applique la sienne, et `|` comme une
tranche `evolution[i:j]` n'y changent rien. Un `out_of_range` donné à
l'appel s'impose à toutes les courbes, pour cet appel seulement.
`Evolution(étapes, out_of_range="clamp")` donne cette politique à chacune des
courbes qu'elle construit.

```python
{{#include ../../tests/python/test_doc_evolution.py:composer}}
```

## Le long d'une ligne

[`pyrucast.evolution.along`](reference/evolution.md#evolution-along) (aussi
`field.along(line)`) rend les valeurs d'un champ aux nœuds **le long d'une
ligne** de points : une courbe par composante, la valeur en fonction de la
**distance parcourue** sur le trajet que forment les points, pris dans
l'ordre.

```python
{{#include ../../tests/python/test_doc_evolution.py:evolution-along}}
```

## Tracer

`plot()` dessine une évolution de nombres en courbe, une ligne par zone, et
une évolution de champs en champ sur le maillage, avec un curseur pour choisir
l'abscisse dans la fenêtre interactive (voir
[Visualisation](visualization.md#tracé-dune-évolution)). Sans `x_label` ni
`y_label`, les axes et le curseur prennent les noms de la variable et de
l'ordonnée. Une table ne se dessine pas en courbe.

```python
{{#include ../../tests/python/test_doc_evolution.py:trace}}
```

## Sauvegarde

Une évolution se [sauvegarde](sauvegarde.md) comme tout objet ; chaque courbe
garde sa politique hors plage, ses noms et, pour une loi, son support. Les
champs qu'elle tabule sont partagés avec les autres objets du même fichier :
sauvés ensemble, l'évolution et un champ qu'elle tabule reviennent liés.

## Côté Rust

`SubEvolution` porte :

- `abscissas`, un `Vec<f64>` plat : `dims` nombres par échantillon, les
  échantillons triés dans l'ordre de leurs tuples (première variable, puis
  deuxième…) ;
- `dims`, le nombre de variables, de 1 à `MAX_ABSCISSAS` (4) ;
- `abscissa_type`, un `Vec<String>`, un nom par variable, jamais vide ;
- `out_of_range` (`OutOfRange`) ;
- `values`, un `Values`, qui range les valeurs une fois pour toute la courbe :
  `Scalar { values, ordinate_type, support }` pour une loi,
  `Node(Vec<Handle<SubNodeField>>)` ou `Element(Vec<Handle<SubElementField>>)`
  pour des champs, tenus par `Handle`, donc partagés. Seule une loi a une
  ordonnée et un support, et le type le dit.

`SubEvolution::from_scalars`, `from_node_fields` et `from_element_fields`
prennent des échantillons dont l'abscisse implémente `Abscissa` : un `f64`, un
`[f64; N]` ou un `Vec<f64>`. Ils posent les noms par défaut
(`default_abscissa_types`, `DEFAULT_ORDINATE`) ; `with_abscissa_types`,
`with_ordinate_type` et `with_support` les changent.

`Evolution` est l'agrégat de `Handle<SubEvolution>`, sans autre membre : la
politique hors plage est celle de chaque courbe, qu'un `Some(policy)` passé à
l'interpolation remplace le temps d'un appel. `check_push` refuse une courbe
dont les valeurs ne sont pas du même genre que celles des autres.
`Evolution::from_scalars`, `from_node_fields` et `from_element_fields` sont les
constructeurs que Python appelle ; `with_support(&espace)` pose chaque loi sur
chaque sous-espace.

**Interpolation.** `interpolate_scalar(s)` prend des valeurs nommées,
`&[(&str, f64)]`. `interpolate_node_field` et `interpolate_element_field`
prennent un `Input` : `Input::Uniform(&[("T", 170.0)])` pour des valeurs
constantes en espace, `Input::Field(&champ)` pour un champ. Une interrogation
pèse au plus deux échantillons par variable, donc au plus 16. `gather` les
trouve par recherche dichotomique, variable après variable, et range leurs
poids dans un tableau de taille fixe, sur la pile : les poids ne demandent
aucune allocation. Pour des champs, la somme pondérée s'accumule dans **un**
tampon neuf, chaque échantillon lu à son tour.

**Appliquer à un champ.** Quelles composantes chaque loi lit et quelle
politique elle applique se décident une fois, avant de parcourir le champ. Les
lignes du champ sont ensuite traitées en parallèle, sans allocation ; chaque
ligne du résultat est écrite une fois, depuis sa propre ligne d'entrée, si bien
que le résultat ne dépend pas du nombre de fils.

```rust,ignore
{{#include ../../tests/doc_conteneurs.rs:evolution}}
```
