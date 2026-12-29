# Champ aux points de Gauss (ElementField/SubElementField)

Un champ aux points de Gauss porte des valeurs **par maille et par point de
Gauss** : là où un [champ aux nœuds](node-field.md) donne une valeur à chaque
nœud, celui-ci en donne une à chaque point d'intégration de chaque maille. Deux
mailles voisines ne partagent donc rien, et le champ peut sauter d'une maille à
l'autre. C'est un [agrégat](aggregate.md) de **zones** :

- une **zone** (`SubElementField`) porte les valeurs d'un **sous-espace** d'un
  [espace éléments finis](fe-space.md), c'est-à-dire d'une zone de maillage
  munie de sa quadrature ;
- un **champ** (`ElementField`) est une liste de zones, qui n'ont pas forcément
  les mêmes composantes.

On y range ce qui vit aux points où se calculent les intégrales :

- les **propriétés matériau** (module d'Young, coefficient de Poisson,
  conductivité, masse volumique…) ;
- les **variables internes** d'une loi de comportement (déformation plastique,
  endommagement…), gardées d'un pas de calcul au suivant ;
- les **grandeurs dérivées** d'une solution (déformations, contraintes,
  gradients, flux…).

On en construit rarement à la main : la plupart sortent des
[opérateurs](#doù-viennent-ces-champs-et-où-ils-vont) (`material_field`,
`gradient`, `integrate_behavior`…). Les règles communes aux deux familles de
champs (composantes, statistiques, arithmétique) sont décrites dans
[Champ](field.md) ; cette page en donne ce qui est propre aux points de Gauss.

## Créer et lire un champ

`pyrucast.ElementField(fes, [("E", 210e9), "nu"])` crée une zone par
sous-espace de `fes`, avec ces composantes. Un couple `(nom, valeur)` donne à la
composante cette valeur en tout point de Gauss, un nom seul la met à zéro. Sur
un seul sous-espace (`fes[i]`), le champ a une zone.
`pyrucast.ElementField.empty()` est un champ vide, que `|` complète.
`ElementField(fes[i], noms, values=a)` donne une valeur par point de Gauss, à
partir d'une liste ou d'un tableau (voir [Échanger avec
numpy](#échanger-avec-numpy)).
`ElementField.with_components_per_subspace(fes, [["E", "nu"], ["k"]])` donne une
liste de composantes **par** sous-espace, toutes les valeurs à zéro ; pour leur
donner aussi des valeurs, on réunit par `|` un champ par sous-espace. Une liste
vide, un nom en double ou un nombre de listes qui ne correspond pas aux
sous-espaces sont refusés.

On lit **dans une zone** : `champ[i]` ou `champ.unit()` la rendent. Un point s'y
désigne par trois indices : la **maille**, dans l'ordre des mailles de la zone de
maillage ; le **point de Gauss** dans la maille, dans l'ordre de la quadrature ;
la **composante**, par son nom ou par son rang. Un indice hors bornes ou une
composante inconnue lèvent une erreur.

Un champ créé [ne change plus](field.md#un-champ-se-crée-puis-ne-change-plus) :
une opération en rend un nouveau.

```python
{{#include ../../tests/python/test_doc_conteneurs.py:element_field_api}}
```

| `ElementField` | |
|---|---|
| `len(champ)`, `champ[i]`, `for zone in champ`, `unit()`, `\|` | l'interface des [agrégats](aggregate.md) |
| `support()` | le sous-espace de chaque zone, dans l'ordre, partagé |
| `components()` | l'union des composantes des zones |
| `min(c)`, `max(c)`, `sum(c)` | sur toutes les zones qui portent `c` |
| `norm(p)`, `norm(p, [c, …])` | la norme des valeurs aux points de Gauss, sans poids, de toutes les composantes ou de celles nommées, `p = 2` par défaut, `p = 0` pour la plus grande valeur absolue |
| `champ["c"]`, `filter_components([…])`, `rename_component(a, b)` | un champ réduit à ces composantes, ou une composante renommée |
| `add_to_component(c, s)`, `mul_to_component(c, s)`… | un nouveau champ, avec une opération sur une composante |
| `consolidate()` | fond les zones posées sur un même sous-espace (voir [Combiner](#combiner-des-champs)) |
| `restrict(espace)`, `restrict_like(cible)` | le champ relu sur d'autres sous-espaces, à mailles et définition égales (voir [Le support](#le-support--un-espace-éléments-finis)) |
| `plot(…)` | le tracé, voir [Visualisation](#visualisation) |

| `SubElementField` (zone) | |
|---|---|
| `support()` | son sous-espace, partagé |
| `cell_count`, `gauss_count`, `component_count` | les trois dimensions de la zone |
| `value(maille, g, "c")`, `zone[maille, g, "c"]` | une valeur, par nom de composante |
| `get(maille, g, rang)` | une valeur, par rang de composante |
| `point_values(maille, g)` | toutes les composantes d'un point, dans l'ordre |
| `components()`, `component_index("c")` | les composantes, le rang de l'une |
| `numpy.asarray(zone)`, `memoryview(zone)` | ses valeurs, lues sans copie (voir [Échanger avec numpy](#échanger-avec-numpy)) |

Les **positions** des points de Gauss ne sont pas dans le champ : leurs
coordonnées dans l'élément de référence et leurs poids sont sur l'espace
(`fes[i].gauss_xi(g)`, `fes[i].gauss_weight(g)`), et leur position réelle se
calcule à partir des nœuds.

## Échanger avec numpy

Une zone se lit comme un tableau : `numpy.asarray(zone)` rend ses valeurs
**sans les copier**, en lecture seule, sous la forme `(mailles, points de
Gauss, composantes)`, dans l'ordre des trois indices de `zone.get(maille, g,
rang)` : les mailles de la zone de maillage, les points de Gauss de la
quadrature, les composantes de `zone.components()`.

```python
{{#include ../../tests/python/test_doc_numpy.py:numpy_lire_gauss}}
```

Le tableau garde la zone en vie (voir [Modèle
mémoire](memory-model.md#prêter-la-mémoire-à-numpy)). `numpy.array(zone)` en fait
une copie, `memoryview(zone)` donne le même bloc sans numpy. Le champ entier n'est
pas un tableau : on lit zone par zone.

Dans l'autre sens, `ElementField(fes, noms, values=a)` construit une zone à
partir d'un tableau numpy, ou de listes Python de même forme (une liste par
maille, qui contient une liste par point de Gauss) :

- `fes` donne **un** sous-espace : `fes[i]`, ou un espace d'un seul
  sous-espace ;
- `noms` sont des noms seuls, ceux du dernier indice de `a`, dans l'ordre ;
- `a` a la forme que rend `numpy.asarray` : `(mailles, points de Gauss,
  len(noms))`, ou `(mailles, points de Gauss)` pour une seule composante.

```python
{{#include ../../tests/python/test_doc_numpy.py:numpy_construire_gauss}}
```

Les valeurs sont copiées une fois, dans la mémoire du champ. Les refus sont
ceux d'une zone aux nœuds (voir [Donner les
valeurs](node-field.md#donner-les-valeurs)) : une forme qui ne correspond pas, un
tableau qui n'est pas en float64 C-contigu, un couple `(nom, valeur)`, un espace
de plusieurs sous-espaces.

## Composantes

Chaque zone a ses propres composantes, au moins une, chacune nommée une seule
fois. Au niveau du champ, `components()` rend leur **union**, dans l'ordre de
première apparition : une composante peut n'exister que sur certaines zones.
C'est le cas d'un champ matériau multiphysique, qui porte `E` et `nu` sur la
zone de l'élasticité et `k` sur celle de la thermique.

`champ["E"]` et `champ.filter_components(["E", "nu"])` rendent un nouveau champ
réduit à ces composantes. Une zone qui n'en porte aucune disparaît ; une zone
qui n'en porte pas d'autres est **partagée** avec le champ d'origine, sans
copie ; une zone dont il faut retirer des composantes est recopiée.

## Le support : un espace éléments finis

Chaque zone est posée sur **un** sous-espace de l'[espace éléments
finis](fe-space.md), qui fixe ses mailles (celles de sa zone de maillage) et
son nombre de points de Gauss par maille (celui de sa quadrature). Ces deux
dimensions sont lues à la création de la zone et ne changent plus : l'espace a
[scellé](mesh.md#scellement) sa zone de maillage, aucune maille ne peut y être
ajoutée. Les nœuds, eux, peuvent bouger : les valeurs du champ restent ce
qu'elles sont, et les points de Gauss suivent les mailles.

Deux champs se combinent **point à point** seulement s'ils sont posés sur le
**même** espace, au sens du même objet. Deux appels à
`FiniteElementSpace(mesh)` sur un même maillage créent deux espaces distincts,
et leurs champs restent côte à côte au lieu de s'additionner (voir l'exemple
ci-dessous). On construit donc un espace une fois et on le passe à tous les
opérateurs ; `material_field(modele, …)` pose ses zones sur les sous-espaces
des sous-modèles, ceux-là mêmes.

Un champ rend aussi le sien : `champ.support()` donne le sous-espace de chaque
zone, dans l'ordre (`champ.support()[i]` est `champ[i].support()`), et
`zone.support()` celui d'une zone. C'est le même objet, pas une copie : un champ
construit dessus se combine point à point avec le premier. Deux zones posées sur
un même sous-espace le citent deux fois ; `s | s` le garde une fois.

Pour relire un champ sur un autre espace qui a **les mêmes mailles et la même
définition** (même type d'élément, même interpolation, même quadrature),
`element_field.restrict(champ, espace)` le pose sur les sous-espaces de
`espace`. Chaque zone du résultat prend les composantes des zones du champ qui
portent au moins une de ses mailles avec la même définition, et un sous-espace
qui ne partage aucune maille avec le champ n'en donne pas. `element_field.restrict_like(champ,
cible)` reprend en plus les composantes de `cible`, zone par zone, à 0 celles
que le champ n'a pas : le résultat s'additionne alors toujours à `cible`. Une
maille est la même quand elle a les mêmes nœuds dans le même ordre ; une
maille que le champ ne donne pas vaut 0. Pour garder la partie d'un champ
posée sur un maillage, on restreint d'abord son espace :
`champ.restrict(champ.support().restrict(partie))` (voir [Espace éléments
finis](fe-space.md#restreindre-un-espace)).

Un champ reste en revanche sur sa quadrature : une zone d'une autre définition
n'est pas lue, et aucun opérateur ne transporte des valeurs d'une quadrature à
une autre. Pour obtenir un champ sur un autre espace, on l'interpole depuis les
nœuds (`interp_to_gauss`), ou on l'intègre maille par maille vers un espace à un
point par maille (`cell_integral`).

Un champ garde son espace en vie, et l'espace garde son maillage et son
`Coords` : qu'un script ne tienne plus de variable sur l'espace ou le maillage
ne gêne pas le champ. Il ne compte pas les nœuds pour autant ; c'est la zone de
maillage qui les compte (voir [Maillage](mesh.md#un-maillage-compte-ses-nœuds)).

## Combiner des champs

Les opérations suivent les règles de [Champ](field.md#calculer-avec-des-champs) :

- une opération par un scalaire (`champ * 1.1`, `champ + 2.0`…) s'applique à
  toutes les valeurs et rend un nouveau champ ;
- `a + b`, `a - b`, `a * b`, `a / b`, `a ** b` entre deux champs combinent
  une composante que les deux portent sur un même sous-espace, même quand
  chaque côté la range dans une autre de ses zones sur ce sous-espace ; une
  composante ou une zone présente d'un seul côté passe telle quelle ;
- `champ + zone` ne touche que les zones du champ posées sur le même
  sous-espace ;
- entre deux zones, les sous-espaces doivent être les mêmes, sinon c'est une
  erreur ;
- `abs`, `sqrt`, `exp`, `cos`… s'appliquent valeur par valeur, et `champ >= s`
  rend un masque de 0 et de 1 (`mask`).

L'**union** `a | b` compose des zones sans toucher aux valeurs. Elle garde côte
à côte deux zones posées sur le même sous-espace si leurs composantes sont
disjointes, et refuse qu'une même composante y soit portée deux fois.
`consolidate()` fond en une seule zone celles qui partagent un sous-espace.
Contrairement au champ aux nœuds, l'union ne les fond pas d'elle-même.

```python
{{#include ../../tests/python/test_doc_conteneurs.py:element_field_combiner}}
```

`sum(c)` additionne les valeurs de tous les points de Gauss, sans poids : ce
n'est pas une intégrale. L'intégrale d'une composante sur chaque maille est
`cell_integral` (exemple de la section suivante).

## D'où viennent ces champs, et où ils vont

Les opérateurs qui **produisent** un champ aux points de Gauss sont rangés
dans `pyrucast.element_field` (détail dans [Opérateurs sur les
champs](algorithmes/champs.md), [Construction](algorithmes/champs-materiau.md) et
[Comportement](algorithmes/comportement.md)) :

| Famille | Opérateurs |
|---|---|
| matériau | `material_field(modele, [(nom, valeur)…])`, `material_field_per_sub_model`, `sub_material_field` |
| d'un champ aux nœuds | `interp_to_gauss`, `gradient`, `deformation`, `beam_deformation`, `shell_deformation`, `strain` |
| comportement | `initial_state`, `integrate_behavior`, `elastic_stress`, `elastic_strain`, `von_mises`, `principal_stress`, `thermal_strain`, `stress_measure`, `rotate_frame` |
| d'un champ aux points de Gauss | `cell_integral`, `mask`, `consolidate`, `restrict`, `restrict_like` |
| produits de tenseurs | `tensor_dot`, `tensor_ddot` |

`material_field` crée une zone par sous-modèle qui consomme du matériau, sur
l'espace de ce sous-modèle, et ignore les autres (Dirichlet…), comme ceux qui ne
lisent aucune des composantes données. Il garde ce que chaque physique lit et
ignore le reste. Une composante qu'une physique attend peut manquer, parce
qu'une [loi](evolution.md#où-sapplique-une-loi) peut la donner : c'est
l'opérateur qui la lit qui la réclame si elle manque. Deux
sous-modèles posés sur un même sous-espace qui lisent une même composante — une
conduction et une élasticité qui lisent toutes deux `rho` — partagent une seule
zone, puisqu'un sous-espace porte chaque composante dans une seule zone ; avec
`material_field_per_sub_model`, ils doivent alors lui donner la même valeur.

Ces champs sont ensuite **consommés** par l'assemblage (`stiffness`, `mass`,
`tangent`, `internal_forces`, `external_forces`, cf.
[`pyrucast.matrix`](reference/matrix.md)), ramenés aux nœuds (`divergence`,
`to_nodes`), tracés (`plot`) ou exportés (`pyrucast.export.to_arrays(…,
element_fields=[…])`).

```python
{{#include ../../tests/python/test_doc_conteneurs.py:element_field_operateurs}}
```

## Ce qui est mis en cache

Un champ aux points de Gauss ne garde **aucun cache** : il ne contient que ses
valeurs, les noms de ses composantes et ses deux dimensions. Ce qui ne se
calcule qu'une fois vit sur l'espace éléments finis qui le porte :

- les **tables de référence** (coordonnées et poids des points de Gauss,
  fonctions de forme et leurs dérivées en ces points), calculées à la création
  de l'espace ;
- la **coloration des mailles** : des groupes de mailles qui ne partagent aucun
  nœud. Elle sert aux opérateurs qui accumulent des contributions de mailles
  sur les nœuds (l'assemblage d'une matrice, `divergence`, `to_nodes`,
  `internal_forces`, `external_forces`) :
  les mailles d'un même groupe s'écrivent en parallèle sans conflit. Elle est
  calculée au premier de ces calculs, puis resert à tous les suivants sur ce
  sous-espace.

C'est une raison de plus de réutiliser un même espace : un second espace sur
le même maillage refait ses tables et sa coloration.

## Visualisation

`champ.plot(component="E")` trace le champ sur son propre support : chaque zone
retrouve sa zone de maillage par son sous-espace, sans copie. Le rendu reste
**par maille** : dans chaque maille, des valeurs aux nœuds sont ajustées aux
valeurs de Gauss par moindres carrés, sans moyenne avec les mailles voisines,
si bien que les sauts d'une maille à l'autre (contraintes, flux) restent
visibles. `smooth` règle la subdivision des mailles (`0` : une couleur par
maille). Voir [Visualisation](visualization.md).

## Sauvegarde

[`pyrucast.save`](sauvegarde.md) écrit le champ avec son espace, son maillage
et son `Coords`. Des champs sauvegardés dans un **même** fichier partagent
toujours leur espace à la relecture et se combinent point à point ; un champ
relu ne partage pas son espace avec ceux du script qui l'a écrit, ni avec ceux
d'un autre fichier. Le scellement de la zone de maillage est relu avec elle ;
la coloration, elle, n'est pas écrite et se recalcule au premier usage.

## Côté Rust

`SubElementField` porte un `Handle<SubFiniteElementSpace>`, ses noms de
composantes, ses deux dimensions et un `Vec<f64>` à plat, rangé **maille →
point de Gauss → composante** :

```text
values[maille * gauss_count * component_count
       + g * component_count
       + c]
```

Les composantes d'un point sont donc contiguës : `point_values(maille, g)` en
rend la tranche sans copie, et c'est ce que lit un noyau de calcul.
`ElementField` est l'agrégat de `Handle<SubElementField>` ; son `finalize`
refuse une composante portée deux fois sur un même sous-espace.

```rust,ignore
{{#include ../../tests/doc_conteneurs.rs:champ_gauss}}
```

- **Contrat commun.** Les noms de composantes, `min`/`max`/`sum`, les
  opérations par composante et l'arithmétique viennent des traits `SubField`
  et `Field` (`src/containers/field.rs`), partagés avec le champ aux nœuds.
- **Support.** `SubField::same_support` compare les `Handle` par identité
  (`same_object`) : c'est ce qui fait de deux espaces sur un même maillage deux
  supports distincts.
- **Durée de vie.** Le `Handle` de l'espace est un `Arc` : la zone le garde en
  vie, l'espace garde son `SubMesh`, qui garde son `Coords` et compte ses
  nœuds (cf. [Modèle mémoire](memory-model.md)).
- **Coloration.** Un `OnceLock` sur `SubFiniteElementSpace`, rempli par
  `coloring(…)` et marqué `#[serde(skip)]`.
